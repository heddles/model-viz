"""Tiny stdlib HTTP server exposing model statistics as JSON."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from model_viz.render import render_png
from model_viz.shape import model_shape, tensor_points
from model_viz.analysis import correlations, load_benchmarks
from model_viz.readers import (
    gguf_tensor_count,
    read_gguf,
    read_tensor,
    read_safetensors,
    safetensors_tensor_count,
)
from model_viz.viewer import render_index


def list_models(models_dir: Path) -> list[Path]:
    """Sorted regular *.safetensors / *.gguf files directly inside models_dir (no symlinks)."""
    out = []
    try:
        entries = sorted(Path(models_dir).iterdir())
    except OSError:
        return []
    for p in entries:
        if p.suffix in (".safetensors", ".gguf") and p.is_file() and not p.is_symlink():
            out.append(p)
    return out


def resolve(models_dir: Path, model_id: str) -> Path | None:
    """Find a listed file by stem; the id is never used to build a path.

    If both formats share a stem, safetensors wins (listing order is by name).
    """
    matches = [p for p in list_models(models_dir) if p.stem == model_id]
    matches.sort(key=lambda p: p.suffix != ".safetensors")
    return matches[0] if matches else None


class ApiError(Exception):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status = status
        self.msg = msg


def h_models(handler: "Handler", m: re.Match) -> tuple[int, object]:
    result = []
    for p in list_models(handler.server.models_dir):
        gguf = p.suffix == ".gguf"
        item: dict[str, object] = {"id": p.stem, "format": "gguf" if gguf else "safetensors"}
        try:
            item["tensor_count"] = (gguf_tensor_count if gguf else safetensors_tensor_count)(p)
        except (ValueError, OSError) as exc:
            item["error"] = str(exc)
        result.append(item)
    return 200, result


def h_tensors(handler: "Handler", m: re.Match) -> tuple[int, object]:
    path = resolve(handler.server.models_dir, unquote(m.group(1)))
    if path is None:
        raise ApiError(404, "unknown model")
    try:
        rows = list((read_gguf if path.suffix == ".gguf" else read_safetensors)(path))  # fully computed before any byte is sent
    except (ValueError, OSError) as exc:
        raise ApiError(422, f"cannot read model: {exc}") from exc
    return 200, rows


class HtmlBody(str):
    """Marks a handler payload as HTML rather than JSON."""


def h_view(handler: "Handler", m: re.Match) -> tuple[int, object]:
    ids = list(dict.fromkeys(p.stem for p in list_models(handler.server.models_dir)))
    return 200, HtmlBody(render_index(ids))


def h_shape(handler: "Handler", m: re.Match) -> tuple[int, object]:
    # An empty ?tensor= counts as absent, matching h_render.
    name = parse_qs(urlsplit(handler.path).query).get("tensor", [""])[0]
    path = resolve(handler.server.models_dir, unquote(m.group(1)))
    if path is None:
        raise ApiError(404, "unknown model")
    if not name:
        try:
            result = model_shape(path)
        except (ValueError, OSError) as exc:
            raise ApiError(422, f"cannot read model: {exc}") from exc
        return 200, result
    try:
        found = read_tensor(path, name)
    except (ValueError, OSError) as exc:
        raise ApiError(422, f"cannot read model: {exc}") from exc
    if found is None:
        raise ApiError(404, "unknown tensor")
    return 200, {"tensors": [{"name": name, "points": tensor_points(*found)}]}


def h_correlation(handler: "Handler", m: re.Match) -> tuple[int, object]:
    d = handler.server.models_dir
    # Two response shapes (GOAL.md fixes the bare list, so it can't carry a reason):
    # benchmarks.json missing -> {"reason": ..., "rows": []}; otherwise a bare list.
    # An existing but empty/invalid file still yields [].
    if not (d / "benchmarks.json").exists():
        return 200, {"reason": "benchmarks.json missing: add it to the models directory", "rows": []}
    return 200, correlations(list_models(d), load_benchmarks(d))


def h_render(handler: "Handler", m: re.Match) -> tuple[int, object]:
    name = parse_qs(urlsplit(handler.path).query).get("tensor", [""])[0]
    if not name:
        raise ApiError(400, "missing tensor parameter")
    path = resolve(handler.server.models_dir, unquote(m.group(1)))
    if path is None:
        raise ApiError(404, "unknown model")
    try:
        found = read_tensor(path, name)
    except (ValueError, OSError) as exc:
        raise ApiError(422, f"cannot read model: {exc}") from exc
    if found is None:
        raise ApiError(404, "unknown tensor")
    return 200, (b"image/png", render_png(tensor_points(*found)))


# (method, path regex, handler). Later outcomes append rows.
ROUTES: list[tuple[str, re.Pattern, Callable]] = [
    ("GET", re.compile(r"^/api/models$"), h_models),
    ("GET", re.compile(r"^/api/models/([^/]+)/tensors$"), h_tensors),
    ("GET", re.compile(r"^/view$"), h_view),
    ("GET", re.compile(r"^/api/models/([^/]+)/shape$"), h_shape),
    ("GET", re.compile(r"^/api/models/([^/]+)/render\.png$"), h_render),
    ("GET", re.compile(r"^/api/analysis/correlation$"), h_correlation),
]


def _finite(obj):
    """Replace non-finite floats with None so the output is strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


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

    def _send_bytes(self, status: int, body: bytes, ctype: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype.decode())
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _dispatch(self) -> None:
        path = urlsplit(self.path).path
        allowed = []
        try:
            for method, rx, fn in ROUTES:
                m = rx.match(path)
                if not m:
                    continue
                if method == self.command:
                    status, payload = fn(self, m)
                    if isinstance(payload, HtmlBody):
                        self._send_html(status, payload)
                    elif isinstance(payload, tuple):
                        self._send_bytes(status, payload[1], payload[0])
                    else:
                        self._send(status, payload)
                    return
                allowed.append(method)
            if allowed:
                raise ApiError(405, "method not allowed")
            raise ApiError(404, "not found")
        except ApiError as e:
            hdr = {"Allow": ", ".join(sorted(set(allowed)))} if e.status == 405 else None
            self._send(e.status, {"error": e.msg}, hdr)
        except Exception:  # keep serving
            self._send(500, {"error": "internal error"})

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _dispatch

    def log_message(self, format, *args):  # noqa: A002
        pass


def make_server(models_dir: Path, port: int = 0) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.models_dir = Path(models_dir)
    return srv


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="model_viz.server")
    ap.add_argument("--models-dir", required=True, type=Path)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    srv = make_server(args.models_dir, args.port)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
