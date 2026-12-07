"""Tiny stdlib HTTP server exposing model statistics as JSON."""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import threading
from collections import Counter, OrderedDict
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np

from model_viz.sharded import is_index, model_stem, path_signature, referenced_names, referenced_paths
from model_viz.render import SIZE, render_png
from model_viz.fingerprint import classify, model_distances, model_fingerprint
from model_viz.diskcache import DiskCache, default_cache_dir, finite
from model_viz.jobs import TerrainJobs
from model_viz.channels import ChannelJobs
from model_viz.terrain_explain import explain_terrain, load_raw_config
from model_viz.terrain import cell_detail, model_terrain, terrain_diff
from model_viz.shape import model_shape, tensor_entry, tensor_points
from model_viz.analysis import correlations, ids_for_paths, mantel_rows, read_benchmarks
from model_viz.readers import (
    UnsupportedDtype,
    gguf_tensor_count,
    read_gguf,
    read_tensor,
    read_safetensors,
    safetensors_tensor_count,
    tensor_headers,
    tensor_names,
)
from model_viz.guide import guide_example
from model_viz.catalog import build_catalog, model_config
from model_viz.names import names_for_ids
from model_viz.tensor_inspect import inspect_tensor
from model_viz.viewer import render_guide, render_compare, render_error_page, render_index, render_model


MAX_MODEL_DIRS = 256


def _checkpoints_in(directory: Path) -> list[Path]:
    """Sorted regular *.safetensors / *.gguf files and shard indexes directly in ``directory`` (no symlinks)."""
    out = []
    try:
        entries = sorted(Path(directory).iterdir())
    except OSError:
        return []
    for p in entries:
        if (p.suffix in (".safetensors", ".gguf") or is_index(p)) and p.is_file() and not p.is_symlink():
            out.append(p)
    return out


def list_models(models_dir: Path) -> list[Path]:
    """The checkpoints directly inside models_dir, then those inside each of its subdirectories (one level;
    no symlinks, no dot-directories), so ``models/qwen-3b/*.safetensors`` is one hosted model. A shard that
    an index names (in any scanned directory, also as ``tensors/x.safetensors``) is part of that model and not
    listed on its own."""
    found = _checkpoints_in(models_dir)
    try:
        subs = [p for p in sorted(Path(models_dir).iterdir())
                if p.is_dir() and not p.is_symlink() and not p.name.startswith(".")]
    except OSError:
        subs = []
    for d in subs[:MAX_MODEL_DIRS]:
        found.extend(_checkpoints_in(d))
    hidden: set[str] = set()
    for p in found:
        if is_index(p):
            hidden |= referenced_paths(p)
    return [p for p in found if os.path.normpath(p) not in hidden]


def assign_ids(models_dir: Path) -> dict[str, Path]:
    """Map id -> file. Id is the stem when unique and not equal to any listed
    filename; otherwise the full filename. Depends only on directory contents."""
    return ids_for_paths(list_models(models_dir), Path(models_dir))


def resolve(models_dir: Path, model_id: str) -> Path | None:
    """Find a listed file by id (see assign_ids); the id is never used to build a path."""
    return assign_ids(models_dir).get(model_id)


def resolve_or_404(models_dir: Path, model_id: str) -> Path:
    ids = assign_ids(models_dir)
    p = ids.get(model_id)
    if p is not None:
        return p
    cands = sorted(i for i, q in ids.items() if model_stem(q) == model_id)
    if len(cands) >= 2:
        raise ApiError(404, "unknown model; did you mean: " + ", ".join(cands))
    raise ApiError(404, "unknown model")


class ApiError(Exception):
    def __init__(self, status: int, msg: str, extra: dict | None = None):
        super().__init__(msg)
        self.status = status
        self.msg = msg
        self.extra = extra or {}


RENDER_LIST_LIMIT = 50
MAX_RENDER_DIM = 4096
_DIM_RE = re.compile(r"[0-9]+", re.ASCII)


def _render_dim(query: dict[str, list[str]], key: str) -> int | None:
    """None when absent; else int in 1..MAX_RENDER_DIM or ApiError(400)."""
    vals = query.get(key)
    if not vals:
        return None
    err = ApiError(400, f"{key} must be an integer from 1 to {MAX_RENDER_DIM}")
    first = None
    for v in vals:
        if not _DIM_RE.fullmatch(v) or len(v) > 9:
            raise err
        n = int(v)
        if n < 1 or n > MAX_RENDER_DIM:
            raise err
        if first is None:
            first = n
    return first


def _entry(mid: str, p: Path) -> dict:
    gguf = p.suffix == ".gguf"
    item: dict[str, object] = {"id": mid, "format": "gguf" if gguf else "safetensors"}
    try:
        item["tensor_count"] = (gguf_tensor_count if gguf else safetensors_tensor_count)(p)
    except (ValueError, OSError) as exc:
        item["error"] = str(exc)
    return item


def _read_error(mid: str, path: Path, exc: Exception) -> "ApiError":
    """422 whose text equals the /api/models entry error (falls back to str(exc))."""
    err = _entry(mid, path).get("error")
    return ApiError(422, str(err) if err else f"cannot read model: {exc}")


def _tensor_error_count(server, path: Path) -> int:
    try:
        rows = _load_rows(server, path)
    except (ApiError, ValueError, OSError):
        return 0
    return sum(1 for r in rows if r.get("error"))


def _full_entry(server, mid: str, p: Path) -> dict:
    """Header entry plus tensor_error_count (readable models only)."""
    e = _entry(mid, p)
    if "error" not in e:
        e["tensor_error_count"] = _tensor_error_count(server, p)
    return e


def model_names(models_dir: Path) -> dict[str, str]:
    """id -> display name for every hosted model (config.yaml / config.json, else the id)."""
    return names_for_ids(assign_ids(models_dir))


def model_entries(server) -> list[dict]:
    """One /api/models entry per listed file (id, name, format, tensor_count/error, tensor_error_count)."""
    ids = assign_ids(server.models_dir)
    names = names_for_ids(ids)
    out = []
    for mid, p in ids.items():
        e = _full_entry(server, mid, p)
        e["name"] = names[mid]
        out.append(e)
    return out


def _cached_tensor_error_count(server, path: Path) -> int:
    """Tensor errors already known from a finished statistics pass (memory or disk cache); 0 when not
    computed yet. Never reads the weights, so the model list stays fast on a cold cache."""
    try:
        key = (str(path.resolve()), path_signature(path))
        rows = server.stats_cache.get(key)
        if rows is None:
            rows = server.disk.get("stats", key)
    except (ValueError, OSError):
        return 0
    return sum(1 for r in rows if r.get("error")) if isinstance(rows, list) else 0


def view_entries(server) -> list[dict]:
    """One entry per listed file for /view, keyed by assign_ids ids so links resolve. Header-only: listing
    the models must not wait for statistics of every tensor of every model."""
    ids = assign_ids(server.models_dir)
    names = names_for_ids(ids)
    out = []
    for mid, p in ids.items():
        e = _entry(mid, p)
        v = {"id": mid, "name": names[mid]}
        if "error" in e:
            v["error"] = e["error"]
        else:
            n = _cached_tensor_error_count(server, p)
            if n:
                v["tensor_error_count"] = n
        out.append(v)
    return out


def h_model(handler: "Handler", m: re.Match) -> tuple[int, object]:
    mid = unquote(m.group(1))
    path = resolve_or_404(handler.server.models_dir, mid)
    e = _full_entry(handler.server, mid, path)
    if "error" in e:
        raise ApiError(422, e["error"])
    e["name"] = model_names(handler.server.models_dir).get(mid, mid)
    return 200, e


def h_models(handler: "Handler", m: re.Match) -> tuple[int, object]:
    return 200, model_entries(handler.server)


STATS_CACHE_SIZE = 8


class StatsCache:
    """Bounded in-memory LRU of stats rows keyed by (resolved path, mtime_ns, size)."""

    def __init__(self, maxsize: int = STATS_CACHE_SIZE) -> None:
        self.maxsize = maxsize
        self._lock = threading.Lock()
        self._d: OrderedDict = OrderedDict()

    def get(self, key):
        with self._lock:
            rows = self._d.get(key)
            if rows is not None:
                self._d.move_to_end(key)
            return rows

    def put(self, key, rows) -> None:
        with self._lock:
            for k in [k for k in self._d if k[0] == key[0] and k != key]:
                del self._d[k]
            self._d[key] = rows
            self._d.move_to_end(key)
            while len(self._d) > self.maxsize:
                self._d.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._d)


class _Flight:
    """In-flight computation shared by concurrent requests for one key."""

    __slots__ = ("event", "value", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.value = None
        self.error = None


class TerrainCache(StatsCache):
    """LRU of terrain payloads keyed by (resolved path, signature), with single-flight compute."""

    def __init__(self, maxsize: int = STATS_CACHE_SIZE) -> None:
        super().__init__(maxsize)
        self._flights: dict = {}

    def get_or_compute(self, key, compute: Callable[[], object]):
        hit = self.get(key)
        if hit is not None:
            return hit
        with self._lock:
            hit = self._d.get(key)
            if hit is not None:
                self._d.move_to_end(key)
                return hit
            fl = self._flights.get(key)
            leader = fl is None
            if leader:
                fl = self._flights[key] = _Flight()
        if not leader:
            fl.event.wait()
            if fl.error is not None:
                raise fl.error
            return fl.value
        try:
            v = compute()
            self.put(key, v)
            fl.value = v
            return v
        except BaseException as e:
            fl.error = e
            raise
        finally:
            with self._lock:
                self._flights.pop(key, None)
            fl.event.set()


RENDER_CACHE_MAX = 32


class RenderCache:
    """Bounded thread-safe LRU of PNG bytes keyed by (resolved path, signature, tensor, width, height)."""

    def __init__(self, maxsize: int = RENDER_CACHE_MAX) -> None:
        self.maxsize = maxsize
        self._lock = threading.Lock()
        self._d: OrderedDict = OrderedDict()

    def get(self, key):
        with self._lock:
            png = self._d.get(key)
            if png is not None:
                self._d.move_to_end(key)
            return png

    def put(self, key, png: bytes) -> None:
        with self._lock:
            for k in [k for k in self._d if k[0] == key[0] and k[2] == key[2] and k[1] != key[1]]:
                del self._d[k]
            self._d[key] = png
            self._d.move_to_end(key)
            while len(self._d) > self.maxsize:
                self._d.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._d)


def _load_rows(server, path: Path) -> list[dict]:
    reader = read_gguf if path.suffix == ".gguf" else read_safetensors
    cache = server.stats_cache
    try:
        key = (str(path.resolve()), path_signature(path))  # signature taken before reading
        rows = cache.get(key)
        if rows is None:
            def compute():
                hit = server.disk.get("stats", key)
                if isinstance(hit, list):
                    return hit
                with server.heavy:
                    r = list(reader(path))  # fully computed before any byte is sent
                server.disk.put("stats", key, r)
                return r
            rows = server.stats_flights.get_or_compute(key, compute)
            cache.put(key, rows)
    except (ValueError, OSError) as exc:
        raise ApiError(422, f"cannot read model: {exc}") from exc
    return rows


def h_tensors(handler: "Handler", m: re.Match) -> tuple[int, object]:
    path = resolve_or_404(handler.server.models_dir, unquote(m.group(1)))
    return 200, _load_rows(handler.server, path)


class HtmlBody(str):
    """Marks a handler payload as HTML rather than JSON."""


class Redirect(str):
    """Marks a handler payload as a redirect; the string is the Location."""


def h_root(handler: "Handler", m: re.Match) -> tuple[int, object]:
    return 302, Redirect("/view")


def _choices(server) -> list[tuple[str, str]]:
    """(id, display name) of every readable hosted model, for the model switchers."""
    return [(e["id"], e["name"]) for e in view_entries(server) if e.get("error") is None]


def h_view(handler: "Handler", m: re.Match) -> tuple[int, object]:
    return 200, HtmlBody(render_index(view_entries(handler.server)))


def h_guide(handler: "Handler", m: re.Match) -> tuple[int, object]:
    return 200, HtmlBody(render_guide())


def h_guide_example(handler: "Handler", m: re.Match) -> tuple[int, object]:
    return 200, guide_example(m.group(1))


def h_compare(handler: "Handler", m: re.Match) -> tuple[int, object]:
    q = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
    ids = {}
    for name in ("a", "b"):
        v = (q.get(name) or [""])[0]
        if not v or resolve(handler.server.models_dir, v) is None:
            return 404, HtmlBody(render_error_page("Unknown model", f"{name}={v!r}"))
        ids[name] = v
    names = model_names(handler.server.models_dir)
    choices = _choices(handler.server)
    return 200, HtmlBody(render_compare(ids["a"], ids["b"], names, choices))


VIEW_SYNC_ELEMENTS = 16_000_000  # larger models never block the page on the terrain


def _check_layer(path: str, rows: list[dict]) -> str | None:
    """Return an error message if ?layer= is present and invalid, else None."""
    q = parse_qs(urlsplit(path).query, keep_blank_values=True)
    if "layer" not in q:
        return None
    layers = {classify(r["name"])[0] for r in rows} - {None}
    if not layers:
        return "this model has no layers"
    lo, hi = min(layers), max(layers)
    for v in q["layer"]:
        if not (v.isascii() and v.isdigit()) or len(v) > 9:
            return f"layer must be a non-negative integer (valid layers: {lo}\u2013{hi})"
        if not lo <= int(v) <= hi:
            return f"layer {int(v)} is out of range (valid layers: {lo}\u2013{hi})"
    return None


def h_view_model(handler: "Handler", m: re.Match) -> tuple[int, object]:
    mid = unquote(m.group(1))
    path = resolve(handler.server.models_dir, mid)
    if path is None:
        return 404, HtmlBody(render_error_page("Unknown model", mid))
    try:
        hd = _header_data(handler.server, mid, path)
    except ApiError as exc:
        return 422, HtmlBody(render_error_page("Cannot read model", f"cannot read model: {exc}"))
    rows = hd.get("dict_rows")
    if rows is None:
        rows = hd["dict_rows"] = [{"name": n, "dtype": d, "shape": list(s)} for n, d, s in hd["rows"]]
        hd["elems"] = sum(math.prod(s) for _, _, s in hd["rows"])
    bad = _check_layer(handler.path, rows)
    if bad is not None:
        return 400, HtmlBody(render_error_page("Invalid layer", bad))
    q = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
    layer = int(q["layer"][0]) if "layer" in q else None
    terrain = None
    if rows:
        try:
            key = (str(path.resolve()), path_signature(path))  # signature taken before reading
            jobs = handler.server.jobs
            elems = hd["elems"]
            if elems <= VIEW_SYNC_ELEMENTS or jobs.status(key, path)["state"] == "ready":
                terrain = jobs.get(key, path)
            else:
                # Big model: keep the page header-only fast; compute in the background.
                def warm() -> None:
                    try:
                        jobs.get(key, path)
                    except Exception:  # noqa: BLE001 - background warm-up only
                        pass
                threading.Thread(target=warm, daemon=True).start()
                terrain = {"note": "The terrain of this large model is still being computed; "
                                   "reload this page in a little while for the findings."}
        except (ValueError, OSError):
            terrain = None
    try:
        catalog = _catalog_payload(handler.server, mid, path, None)
    except (ApiError, ValueError, OSError):
        catalog = None  # the page falls back to a catalog built from the header rows
    names = model_names(handler.server.models_dir)
    return 200, HtmlBody(render_model(mid, rows, layer, terrain, catalog, names.get(mid), _choices(handler.server)))


def h_terrain(handler: "Handler", m: re.Match) -> tuple[int, object]:
    path = resolve_or_404(handler.server.models_dir, unquote(m.group(1)))
    return 200, _terrain(handler.server, path)


def _terrain(server, path: Path) -> dict:
    try:
        key = (str(path.resolve()), path_signature(path))  # signature taken before reading
        return server.jobs.get(key, path)
    except (ValueError, OSError) as exc:
        raise ApiError(422, f"cannot read model: {exc}") from exc


def h_terrain_explain(handler: "Handler", m: re.Match) -> tuple[int, object]:
    mid = unquote(m.group(1))
    path = resolve_or_404(handler.server.models_dir, mid)
    srv = handler.server
    try:
        key = (str(path.resolve()), path_signature(path))
    except (ValueError, OSError) as exc:
        raise ApiError(422, f"cannot read model: {exc}") from exc
    hd = _header_data(srv, mid, path)
    if "explain" not in hd:
        elems = sum(math.prod(s) for _, _, s in hd["rows"])
        if elems > VIEW_SYNC_ELEMENTS and srv.jobs.status(key, path)["state"] != "ready":
            def warm() -> None:
                try:
                    srv.jobs.get(key, path)
                except Exception:  # noqa: BLE001 - background warm-up only
                    pass
            threading.Thread(target=warm, daemon=True).start()
            return 202, {"state": "computing"}
        hd["explain"] = explain_terrain(_terrain(srv, path), hd["config"], hd["rows"], load_raw_config(path))
    return 200, hd["explain"]


def h_terrain_diff(handler: "Handler", m: re.Match) -> tuple[int, object]:
    q = parse_qs(urlsplit(handler.path).query)
    ids = []
    for k in ("a", "b"):
        v = q.get(k, [""])[0]
        if not v:
            raise ApiError(400, f"missing query parameter: {k}")
        ids.append(v)
    paths = [resolve_or_404(handler.server.models_dir, i) for i in ids]
    ta, tb = (_terrain(handler.server, p) for p in paths)
    return 200, {"a": ids[0], "b": ids[1], **terrain_diff(ta, tb)}


def h_terrain_cell(handler: "Handler", m: re.Match) -> tuple[int, object]:
    path = resolve_or_404(handler.server.models_dir, unquote(m.group(1)))
    q = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
    vals = []
    for name in ("layer", "bin"):
        v = q.get(name, [""])[0]
        if not re.fullmatch(r"[0-9]{1,9}", v):
            raise ApiError(404, f"unknown {name}")
        vals.append(int(v))
    try:
        key = (str(path.resolve()), path_signature(path))
        jobs = handler.server.jobs
        t = jobs.get(key, path)
        cells = jobs.cells(key, path)
    except (ValueError, OSError) as exc:
        raise ApiError(422, f"cannot read model: {exc}") from exc
    out = cell_detail(cells, t, vals[0], vals[1]) if cells else None
    if out is None:
        raise ApiError(404, "unknown cell")
    return 200, out


def h_terrain_status(handler: "Handler", m: re.Match) -> tuple[int, object]:
    path = resolve_or_404(handler.server.models_dir, unquote(m.group(1)))
    try:
        key = (str(path.resolve()), path_signature(path))
    except (ValueError, OSError):
        return 200, {"state": "error", "done": 0, "total": 0}
    return 200, handler.server.jobs.status(key, path)


def _channels_key(handler: "Handler", m: re.Match) -> tuple[Path, tuple]:
    path = resolve_or_404(handler.server.models_dir, unquote(m.group(1)))
    try:
        return path, (str(path.resolve()), path_signature(path))
    except (ValueError, OSError) as exc:
        raise ApiError(422, f"cannot read model: {exc}") from exc


def h_channels(handler: "Handler", m: re.Match) -> tuple[int, object]:
    path, key = _channels_key(handler, m)
    jobs = handler.server.channel_jobs
    try:
        elems = 0
        for _, _, s in tensor_headers(path):
            n = 1
            for d in s:
                n *= d
            elems += n
        res = jobs.get(key, path, sync=elems <= VIEW_SYNC_ELEMENTS)
    except (ValueError, OSError) as exc:
        raise ApiError(422, f"cannot read model: {exc}") from exc
    if res is None:
        st = jobs.status(key)
        if st["state"] == "error":
            raise ApiError(500, f"channel scan failed: {st.get('error')}")
        return 202, {"state": "computing", "progress": st["progress"]}
    return 200, res


def h_channels_status(handler: "Handler", m: re.Match) -> tuple[int, object]:
    _, key = _channels_key(handler, m)
    return 200, handler.server.channel_jobs.status(key)


def _fingerprint(server, path: Path) -> dict:
    key = (str(path.resolve()), path_signature(path))
    fp = server.fp_cache.get(key)
    if fp is None:
        fp = server.disk.get("fingerprint", key)
        if not isinstance(fp, dict):
            with server.heavy:
                fp = model_fingerprint(path)
            server.disk.put("fingerprint", key, fp)
        server.fp_cache.put(key, fp)
    return fp


def h_fingerprint(handler: "Handler", m: re.Match) -> tuple[int, object]:
    path = resolve_or_404(handler.server.models_dir, unquote(m.group(1)))
    try:
        return 200, _fingerprint(handler.server, path)
    except (ValueError, OSError) as exc:
        raise ApiError(422, f"cannot read model: {exc}") from exc


def h_distances(handler: "Handler", m: re.Match) -> tuple[int, object]:
    ids, fps, skipped = [], [], []
    for mid, p in assign_ids(handler.server.models_dir).items():
        try:
            fps.append(_fingerprint(handler.server, p))
            ids.append(mid)
        except (ValueError, OSError) as exc:
            skipped.append({"id": mid, "error": str(exc) or type(exc).__name__})
    return 200, {"models": ids, "matrix": model_distances(fps), "skipped": skipped}


def h_shape(handler: "Handler", m: re.Match) -> tuple[int, object]:
    mid = unquote(m.group(1))
    # A present-but-empty ?tensor= is a client error; repeated names are
    # deduplicated, keeping request order, and blank entries among them are dropped.
    raw = parse_qs(urlsplit(handler.path).query, keep_blank_values=True).get("tensor", [])
    if raw and not any(raw):
        raise ApiError(400, "empty tensor parameter")
    names = list(dict.fromkeys(n for n in raw if n))
    path = resolve_or_404(handler.server.models_dir, mid)
    if not names:
        try:
            result = model_shape(path)
        except (ValueError, OSError) as exc:
            raise _read_error(mid, path, exc) from exc
        return 200, result
    out = []
    for name in names:
        try:
            found = read_tensor(path, name)
        except UnsupportedDtype as exc:
            raise ApiError(422, str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise _read_error(mid, path, exc) from exc
        if found is None:
            raise ApiError(404, "unknown tensor")
        out.append(tensor_entry(name, *found))
    return 200, {"tensors": out}


def h_correlation(handler: "Handler", m: re.Match) -> tuple[int, object]:
    d = handler.server.models_dir
    res = read_benchmarks(d)
    if res.reason:
        handler.resp_headers["X-Benchmarks-Warning"] = res.reason
    return 200, correlations(list_models(d), res.data, d)


def h_mantel(handler: "Handler", m: re.Match) -> tuple[int, object]:
    d = handler.server.models_dir
    res = read_benchmarks(d)
    if res.reason:
        handler.resp_headers["X-Benchmarks-Warning"] = res.reason
    return 200, mantel_rows(list_models(d), res.data, d)


def h_render(handler: "Handler", m: re.Match) -> tuple[int, object]:
    mid = unquote(m.group(1))
    name = parse_qs(urlsplit(handler.path).query).get("tensor", [""])[0]
    path = resolve_or_404(handler.server.models_dir, mid)
    if not name:
        try:
            names = tensor_names(path)
        except (ValueError, OSError) as exc:
            raise _read_error(mid, path, exc) from exc
        extra: dict = {"tensors": names[:RENDER_LIST_LIMIT]}
        if len(names) > RENDER_LIST_LIMIT:
            extra["truncated"] = True
        raise ApiError(400, "missing tensor parameter", extra)
    dims = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
    w = _render_dim(dims, "width")
    h = _render_dim(dims, "height")
    w = SIZE if w is None else w
    h = SIZE if h is None else h
    cache = handler.server.render_cache
    try:
        key = (str(path.resolve()), path_signature(path), name, w, h)  # signature taken before reading
    except (ValueError, OSError) as exc:
        raise _read_error(mid, path, exc) from exc
    png = cache.get(key)
    if png is None:
        try:
            found = read_tensor(path, name)
        except UnsupportedDtype as exc:
            raise ApiError(422, str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise _read_error(mid, path, exc) from exc
        if found is None:
            raise ApiError(404, "unknown tensor")
        with handler.server.heavy:
            png = bytes(render_png(tensor_points(*found), w, h))
        cache.put(key, png)
    return 200, (b"image/png", png)


def _header_data(server, mid: str, path: Path) -> dict:
    """{"rows", "config", "catalog" (built lazily)} cached per (resolved path, signature)."""
    try:
        key = (str(path.resolve()), path_signature(path))  # signature taken before reading
        hit = server.catalog_cache.get(key)
        if hit is None:
            hit = {"rows": tensor_headers(path), "config": model_config(path), "catalog": None}
            server.catalog_cache.put(key, hit)
    except (ValueError, OSError) as exc:
        raise _read_error(mid, path, exc) from exc
    return hit


def h_catalog(handler: "Handler", m: re.Match) -> tuple[int, object]:
    mid = unquote(m.group(1))
    path = resolve_or_404(handler.server.models_dir, mid)
    q = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
    layer = None
    if "layer" in q:
        if not _DIM_RE.fullmatch(q["layer"][0]) or len(q["layer"][0]) > 9:
            raise ApiError(400, "layer must be a non-negative integer")
        layer = int(q["layer"][0])
    return 200, _catalog_payload(handler.server, mid, path, layer)


def _catalog_payload(server, mid: str, path: Path, layer: int | None = None) -> dict:
    """The /api/models/{id}/catalog body; also embedded in /view/{id}."""
    from model_viz import roles

    hd = _header_data(server, mid, path)
    rows, config = hd["rows"], hd["config"]
    if layer is None:
        if hd["catalog"] is None:
            hd["catalog"] = build_catalog(rows)
        cat = hd["catalog"]
    else:
        cat = build_catalog(rows, layer)
    fmt = "gguf" if path.suffix == ".gguf" else "safetensors"
    dtypes = Counter(d for _, d, s in rows if len(s) >= 2)
    fmt_desc = fmt + (", " + ", ".join(d for d, _ in dtypes.most_common(2)) if dtypes else "")
    describe = roles.describe_model(config, fmt_desc, len(rows))
    if not describe.get("title"):
        describe["title"] = mid
    return {"model": {"id": mid, "name": model_names(server.models_dir).get(mid, mid), "format": fmt, "tensor_count": len(rows), "config": config,
                      "describe": describe}, **cat}


_ATTN_QKV = ("q_proj", "k_proj", "v_proj", "attn_q", "attn_k", "attn_v")


def h_inspect(handler: "Handler", m: re.Match) -> tuple[int, object]:
    mid = unquote(m.group(1))
    raw = parse_qs(urlsplit(handler.path).query, keep_blank_values=True).get("tensor", [])
    if not raw or not raw[0]:
        raise ApiError(400, "empty tensor parameter" if raw else "missing tensor parameter")
    name = raw[0]
    path = resolve_or_404(handler.server.models_dir, mid)
    srv = handler.server
    try:
        key = (str(path.resolve()), path_signature(path), name)  # signature taken before reading
    except (ValueError, OSError) as exc:
        raise _read_error(mid, path, exc) from exc
    config = model_config(path)
    res = srv.inspect_cache.get(key)
    if res is None:
        res = srv.disk.get("inspect", key)
    if res is None:
        try:
            found = read_tensor(path, name)
        except UnsupportedDtype as exc:
            raise ApiError(422, str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise _read_error(mid, path, exc) from exc
        if found is None:
            raise ApiError(404, "unknown tensor")
        shape, values = found
        gs = None
        if config and config.get("head_dim") and any(t in name for t in _ATTN_QKV):
            gs = config["head_dim"]
        try:
            with srv.heavy:
                res = inspect_tensor(shape, values, group_size=gs)
        except ValueError as exc:
            raise ApiError(422, f"cannot inspect tensor: {exc}") from exc
        dtype = next((d for n, d, _ in _header_data(srv, mid, path)["rows"] if n == name), "")
        res = finite({"name": name, "dtype": dtype, "shape": list(shape), **res})
        srv.disk.put("inspect", key, res)
    srv.inspect_cache.put(key, res)
    out = dict(res)
    out["config"] = config
    try:
        from model_viz import roles
    except ImportError:  # roles.py is owned by another change
        roles = None
    role = None
    if roles is not None:
        role = roles.describe_tensor(name, tuple(out["shape"]), out["dtype"], config)
        out["format"] = roles.explain_format(out["dtype"], None)
        out["patterns"] = [{**p, "explain": roles.explain_pattern(p, role, config)} for p in out["patterns"]]
    out["role"] = role
    if roles is not None:
        out["glossary"] = roles.glossary()
        out["reading"] = roles.tensor_reading(out, role or {}, name)
    return 200, out


def _load_matrix(values, shape: tuple[int, ...]) -> np.ndarray:
    """The whole tensor as a float32 array (rows x cols; 1-D stays 1-D), read in bounded chunks."""
    from model_viz.tensor_inspect import CHUNK_ELEMS, _read_rows
    rows = int(shape[0]) if shape else 1
    cols = int(math.prod(shape[1:])) if len(shape) > 1 else 1
    if len(shape) <= 1:
        return np.asarray(_read_rows(values, 0, 1, rows)[0], dtype=np.float32)
    out = np.empty((rows, cols), np.float32)
    step = max(1, CHUNK_ELEMS // max(1, cols))
    for r0 in range(0, rows, step):
        out[r0:r0 + step] = _read_rows(values, r0, min(rows, r0 + step), cols)
    return out


def h_insights(handler: "Handler", m: re.Match) -> tuple[int, object]:
    """Static weight diagnostics for one tensor (spectrum, heads or key-value memory, outliers), computed on demand
    and cached in memory and on disk. /view and /inspect never wait for it."""
    from model_viz import insights
    mid = unquote(m.group(1))
    raw = parse_qs(urlsplit(handler.path).query, keep_blank_values=True).get("tensor", [])
    if not raw or not raw[0]:
        raise ApiError(400, "empty tensor parameter" if raw else "missing tensor parameter")
    name = raw[0]
    path = resolve_or_404(handler.server.models_dir, mid)
    srv = handler.server
    try:
        key = (str(path.resolve()), path_signature(path), name, insights.VERSION)  # signature taken before reading
    except (ValueError, OSError) as exc:
        raise _read_error(mid, path, exc) from exc

    def compute() -> dict:
        hit = srv.disk.get("insights", key)
        if isinstance(hit, dict):
            return hit
        try:
            found = read_tensor(path, name)
        except UnsupportedDtype as exc:
            raise ApiError(422, str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise _read_error(mid, path, exc) from exc
        if found is None:
            raise ApiError(404, "unknown tensor")
        shape, values = found
        numel = math.prod(shape) if shape else 1
        config = model_config(path)
        dtype = next((d for n, d, _ in _header_data(srv, mid, path)["rows"] if n == name), "")
        if numel > insights.MAX_NUMEL:
            res = {"version": insights.VERSION, "name": name, "shape": list(shape), "numel": int(numel),
                   "kind": insights.kind_of(name, len(shape)), "spectral": None, "structure": None, "outliers": None,
                   "skipped": (f"This tensor has {numel:,} weights, more than the {insights.MAX_NUMEL:,} that are "
                               "analysed on demand, so the spectrum, structure and outlier scan are skipped.")}
        else:
            role = None
            try:
                from model_viz import roles
                role = roles.describe_tensor(name, list(shape), dtype, config)
            except ImportError:
                pass
            try:
                with srv.heavy:
                    w = _load_matrix(values, tuple(shape))
                    res = insights.compute(w, name, role, config)
            except (ValueError, OSError) as exc:
                raise _read_error(mid, path, exc) from exc
        res = finite(res)
        srv.disk.put("insights", key, res)
        return res

    res = srv.insights_cache.get(key)
    if res is None:
        res = srv.stats_flights.get_or_compute(("insights",) + key, compute)
        srv.insights_cache.put(key, res)
    return 200, res


STATIC_DIR = Path(__file__).parent / "static"
_JS = b"application/javascript; charset=utf-8"
_CSS = b"text/css; charset=utf-8"
_WOFF2 = b"font/woff2"
STATIC_FILES = {"viewer.js": _JS, "terrain.js": _JS, "model.js": _JS, "common.js": _JS, "heatmap.js": _JS,
                "panel.js": _JS, "explorer.js": _JS, "index.js": _JS, "overview.js": _JS, "switcher.js": _JS, "scope.js": _JS, "insights.js": _JS,
                "ui.js": _JS, "app.css": _CSS, "design.css": _CSS,
                "fonts/HankenGrotesk-Regular.woff2": _WOFF2, "fonts/HankenGrotesk-Medium.woff2": _WOFF2,
                "fonts/HankenGrotesk-SemiBold.woff2": _WOFF2, "fonts/OFL.txt": b"text/plain; charset=utf-8"}


def h_static(handler: "Handler", m: re.Match) -> tuple[int, object]:
    name = m.group(1)
    ctype = STATIC_FILES.get(name)
    if ctype is None:
        raise ApiError(404, "not found")
    try:
        return 200, (ctype, (STATIC_DIR / name).read_bytes())
    except OSError as exc:
        raise ApiError(404, "not found") from exc


# (method, path regex, handler). Later outcomes append rows.
ROUTES: list[tuple[str, re.Pattern, Callable]] = [
    ("GET", re.compile(r"^/api/models$"), h_models),
    ("GET", re.compile(r"^/api/models/([^/]+)$"), h_model),
    ("GET", re.compile(r"^/api/models/([^/]+)/tensors$"), h_tensors),
    ("GET", re.compile(r"^/$"), h_root),
    ("GET", re.compile(r"^/view$"), h_view),
    ("GET", re.compile(r"^/guide$"), h_guide),
    ("GET", re.compile(r"^/guide/examples/(smooth|ridge|step)\.json$"), h_guide_example),
    ("GET", re.compile(r"^/compare$"), h_compare),
    ("GET", re.compile(r"^/view/([^/]+)$"), h_view_model),
    ("GET", re.compile(r"^/api/models/([^/]+)/shape$"), h_shape),
    ("GET", re.compile(r"^/api/models/([^/]+)/fingerprint$"), h_fingerprint),
    ("GET", re.compile(r"^/api/models/([^/]+)/terrain$"), h_terrain),
    ("GET", re.compile(r"^/api/models/([^/]+)/terrain/status$"), h_terrain_status),
    ("GET", re.compile(r"^/api/models/([^/]+)/terrain/explain$"), h_terrain_explain),
    ("GET", re.compile(r"^/api/models/([^/]+)/terrain/cell$"), h_terrain_cell),
    ("GET", re.compile(r"^/api/models/([^/]+)/channels$"), h_channels),
    ("GET", re.compile(r"^/api/models/([^/]+)/channels/status$"), h_channels_status),
    ("GET", re.compile(r"^/api/models/([^/]+)/render\.png$"), h_render),
    ("GET", re.compile(r"^/api/models/([^/]+)/catalog$"), h_catalog),
    ("GET", re.compile(r"^/api/models/([^/]+)/inspect$"), h_inspect),
    ("GET", re.compile(r"^/api/models/([^/]+)/insights$"), h_insights),
    ("GET", re.compile(r"^/api/analysis/correlation$"), h_correlation),
    ("GET", re.compile(r"^/api/analysis/distances$"), h_distances),
    ("GET", re.compile(r"^/api/analysis/mantel$"), h_mantel),
    ("GET", re.compile(r"^/api/analysis/terrain-diff$"), h_terrain_diff),
    ("GET", re.compile(r"^/static/(viewer\.js|terrain\.js|model\.js|common\.js|heatmap\.js|panel\.js|explorer\.js|index\.js|overview\.js|switcher\.js|scope\.js|insights\.js|ui\.js|app\.css|design\.css|fonts/(?:HankenGrotesk-(?:Regular|Medium|SemiBold)\.woff2|OFL\.txt))$"), h_static),
]


_finite = finite


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, payload: object, headers: dict | None = None) -> None:
        body = json.dumps(_finite(payload), allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_html(self, status: int, text: str) -> None:
        self._send_bytes(status, text.encode("utf-8"), b"text/html; charset=utf-8")

    def _send_redirect(self, status: int, location: str) -> None:
        self.send_response(status)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send_bytes(self, status: int, body: bytes, ctype: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype.decode())
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _dispatch(self) -> None:
        self.resp_headers = {}
        path = urlsplit(self.path).path
        allowed = []
        try:
            for method, rx, fn in ROUTES:
                m = rx.match(path)
                if not m:
                    continue
                if method == self.command or (self.command == "HEAD" and method == "GET"):
                    status, payload = fn(self, m)
                    if isinstance(payload, Redirect):
                        self._send_redirect(status, payload)
                    elif isinstance(payload, HtmlBody):
                        self._send_html(status, payload)
                    elif isinstance(payload, tuple):
                        self._send_bytes(status, payload[1], payload[0])
                    else:
                        self._send(status, payload, self.resp_headers)
                    return
                allowed.append(method)
            if self.command in ("GET", "HEAD") and path.startswith("/view/"):
                self._send_html(404, render_error_page("Not found", unquote(path)))
                return
            if allowed:
                raise ApiError(405, "method not allowed")
            raise ApiError(404, "not found")
        except ApiError as e:
            hdr = {"Allow": ", ".join(sorted(set(allowed)))} if e.status == 405 else None
            self._send(e.status, {**e.extra, "error": e.msg}, hdr)
        except Exception:  # keep serving
            self._send(500, {"error": "internal error"})

    do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = do_PATCH = _dispatch

    def log_message(self, format, *args):  # noqa: A002
        pass


class _Server(ThreadingHTTPServer):
    request_queue_size = 128  # default 5 drops SYNs under bursts, adding ~1s retries


def make_server(models_dir: Path, port: int = 0, cache_dir: Path | None = None) -> ThreadingHTTPServer:
    srv = _Server(("127.0.0.1", port), Handler)
    srv.models_dir = Path(models_dir)
    srv.stats_cache = StatsCache()
    srv.stats_flights = TerrainCache()
    srv.fp_cache = StatsCache()
    srv.terrain_cache = TerrainCache()
    srv.disk = DiskCache(cache_dir if cache_dir is not None else default_cache_dir())
    srv.heavy = threading.BoundedSemaphore(2)  # at most two heavy jobs at once
    srv.jobs = TerrainJobs(srv.disk, srv.terrain_cache, srv.heavy,
                        compute=lambda path, progress=None: model_terrain(path, progress=progress))
    srv.channel_jobs = ChannelJobs(srv.disk, srv.heavy)
    srv.render_cache = RenderCache()
    srv.catalog_cache = StatsCache()
    srv.inspect_cache = RenderCache(64)
    srv.insights_cache = RenderCache(64)
    return srv


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="model_viz.server")
    ap.add_argument("--models-dir", required=True, type=Path)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="disk cache directory (default $MODEL_VIZ_CACHE or ~/.cache/model-viz)")
    return ap


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    srv = make_server(args.models_dir, args.port, args.cache_dir)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
