#!/usr/bin/env python3
"""Black-box check of the goal in GOAL.md. Standard library only, so it does not depend on
the code it judges.

    python3 goal/goal_check.py [--python PATH]      # PATH: interpreter that can import model_viz

Prints a PASS/FAIL line per outcome, then `GOAL: passed/total`. Exit status is 0 only when
every outcome passes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

STDS = {"m1": 0.02, "m2": 0.04, "m3": 0.06, "m4": 0.08, "m5": 0.10}
LAYERS = {"layer0.weight": (8, 8), "layer1.weight": (4, 8)}


# ---------------------------------------------------------------- fixtures
def write_safetensors(path: Path, tensors: dict[str, tuple[tuple[int, ...], list[float]]]) -> None:
    header, blobs, offset = {}, [], 0
    for name, (shape, values) in tensors.items():
        raw = struct.pack(f"<{len(values)}f", *values)
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    head = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


def _gstr(s: str) -> bytes:
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path: Path, name: str, shape: tuple[int, ...], values: list[float]) -> None:
    out = b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
    out += _gstr("general.architecture") + struct.pack("<I", 8) + _gstr("test")
    out += _gstr(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in reversed(shape))
    out += struct.pack("<IQ", 0, 0)
    out += b"\0" * (-len(out) % 32)
    out += struct.pack(f"<{len(values)}f", *values)
    path.write_bytes(out)


def make_models(d: Path) -> dict[str, dict[str, list[float]]]:
    rng = random.Random(1234)
    weights: dict[str, dict[str, list[float]]] = {}
    for mid, std in STDS.items():
        weights[mid] = {n: [rng.gauss(0, std) for _ in range(a * b)] for n, (a, b) in LAYERS.items()}
        write_safetensors(d / f"{mid}.safetensors", {n: (LAYERS[n], v) for n, v in weights[mid].items()})
    write_safetensors(d / "m1copy.safetensors", {n: (LAYERS[n], v) for n, v in weights["m1"].items()})
    g = [rng.gauss(0, 0.05) for _ in range(12)]
    write_gguf(d / "g1.gguf", "blk.0.weight", (3, 4), g)
    weights["g1"] = {"blk.0.weight": g}
    (d / "bad.safetensors").write_bytes(struct.pack("<Q", 1 << 60) + b"{}")
    bench = {mid: {"bench_a": 40 + 400 * std, "bench_b": 90 - 300 * std} for mid, std in STDS.items()}
    (d / "benchmarks.json").write_text(json.dumps(bench))
    return weights


# ---------------------------------------------------------------- http
class Fail(Exception):
    pass


def get(base: str, path: str, ok: tuple[int, ...] = (200,), raw: bool = False):
    try:
        with urllib.request.urlopen(base + path, timeout=15) as r:
            body, status, ctype = r.read(), r.status, r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        body, status, ctype = e.read(), e.code, e.headers.get("Content-Type", "")
    except Exception as e:  # noqa: BLE001
        raise Fail(f"GET {path}: {e}") from e
    if status not in ok:
        raise Fail(f"GET {path}: HTTP {status}, expected {ok}")
    if raw:
        return status, ctype, body
    try:
        return json.loads(body)
    except ValueError as e:
        raise Fail(f"GET {path}: body is not JSON") from e


def need(cond: bool, msg: str) -> None:
    if not cond:
        raise Fail(msg)


# ---------------------------------------------------------------- outcomes
def g1(base, w):
    models = get(base, "/api/models")
    need(isinstance(models, list), "expected a JSON list")
    ids = {m.get("id"): m for m in models}
    for mid in STDS:
        need(mid in ids, f"model {mid} not listed")
        need(ids[mid].get("format") == "safetensors", f"{mid}: format is {ids[mid].get('format')!r}")
        need(ids[mid].get("tensor_count") == len(LAYERS), f"{mid}: tensor_count {ids[mid].get('tensor_count')}")


def g2(base, w):
    rows = get(base, "/api/models/m3/tensors")
    need([r.get("name") for r in rows] == list(LAYERS), f"tensor order/names: {[r.get('name') for r in rows]}")
    for r in rows:
        for k in ("dtype", "shape", "mean", "std", "l2_norm", "zero_fraction"):
            need(k in r, f"{r.get('name')}: missing {k}")
        need(r["shape"] == list(LAYERS[r["name"]]), f"{r['name']}: shape {r['shape']}")
        vals = w["m3"][r["name"]]
        mean = sum(vals) / len(vals)
        std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
        need(abs(r["std"] - std) <= 0.1 * std, f"{r['name']}: std {r['std']} vs {std:.5f}")
        need(abs(r["l2_norm"] - math.sqrt(sum(v * v for v in vals))) <= 0.1 * r["l2_norm"], f"{r['name']}: l2_norm")


def shape(base, mid):
    s = get(base, f"/api/models/{mid}/shape")
    need(isinstance(s.get("tensors"), list), "no tensors list")
    need([t.get("name") for t in s["tensors"]] == list(LAYERS), "tensor names/order differ from the file")
    for t in s["tensors"]:
        pts = t.get("points")
        need(isinstance(pts, list) and len(pts) >= 1, f"{t.get('name')}: no points")
        for p in pts:
            need(len(p) == 3 and all(isinstance(c, (int, float)) and math.isfinite(c) for c in p),
                 f"{t.get('name')}: bad point {p!r}")
    return s


def g3(base, w):
    a, b, c = shape(base, "m1"), shape(base, "m5"), shape(base, "m1copy")
    need(a == c, "identical weights gave different shapes (not deterministic)")
    need(a != b, "same architecture, different weights gave the same shape (derived from architecture only)")


def png_size(body: bytes) -> tuple[int, int]:
    need(body[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG")
    return struct.unpack(">II", body[16:24])


def g4(base, w):
    _, ctype, one = get(base, "/api/models/m1/render.png?tensor=layer0.weight", raw=True)
    need("image/png" in ctype, f"Content-Type {ctype!r}")
    wd, ht = png_size(one)
    need(wd > 0 and ht > 0, "empty image")
    _, _, five = get(base, "/api/models/m5/render.png?tensor=layer0.weight", raw=True)
    png_size(five)
    need(one != five, "different weights rendered the same image")


def g5(base, w):
    _, ctype, body = get(base, "/view", raw=True)
    need("text/html" in ctype, f"Content-Type {ctype!r}")
    need(len(body) > 200, "page is nearly empty")
    low = body.lower()
    need(b"/api/models" in low or b"m1" in low, "page neither lists models nor calls /api/models")


def g6(base, w):
    ids = {m.get("id"): m for m in get(base, "/api/models")}
    need("g1" in ids, "g1.gguf not listed")
    need(ids["g1"].get("format") == "gguf", f"format {ids['g1'].get('format')!r}")
    rows = get(base, "/api/models/g1/tensors")
    need(len(rows) == 1 and rows[0]["name"] == "blk.0.weight", f"tensors: {rows}")
    need(sorted(rows[0]["shape"]) == [3, 4], f"shape {rows[0]['shape']}")
    shape_g = get(base, "/api/models/g1/shape")
    need(len(shape_g.get("tensors", [])) == 1, "no shape for the gguf tensor")


def g7(base, w):
    get(base, "/api/models/bad/tensors", ok=tuple(range(400, 500)))
    get(base, "/api/models/does-not-exist/tensors", ok=tuple(range(400, 500)))
    need(len(get(base, "/api/models")) >= len(STDS), "server stopped listing models after bad input")
    get(base, "/api/models/m1/render.png?tensor=no.such.tensor", ok=tuple(range(400, 500)), raw=True)


def g8(base, w):
    rows = get(base, "/api/analysis/correlation")
    need(isinstance(rows, list) and rows, "empty or not a list")
    for r in rows:
        for k in ("descriptor", "benchmark", "pearson", "spearman", "n"):
            need(k in r, f"missing {k}")
    for bench, sign in (("bench_a", 1), ("bench_b", -1)):
        hit = [r for r in rows if r["descriptor"] == "std" and r["benchmark"] == bench]
        need(len(hit) == 1, f"no (std, {bench}) row")
        need(hit[0]["n"] == len(STDS), f"(std, {bench}) n={hit[0]['n']}, expected {len(STDS)}")
        need(sign * hit[0]["pearson"] > 0.9, f"(std, {bench}) pearson={hit[0]['pearson']}, expected {sign}*>0.9")
        need(sign * hit[0]["spearman"] > 0.9, f"(std, {bench}) spearman={hit[0]['spearman']}")


OUTCOMES = [
    ("G1", "lists safetensors models", g1), ("G2", "per-tensor statistics", g2),
    ("G3", "3D shape from weights", g3), ("G4", "tensor shape renders to PNG", g4),
    ("G5", "browser viewer page", g5), ("G6", "GGUF files", g6),
    ("G7", "hostile files rejected, server survives", g7), ("G8", "shape/benchmark correlation", g8),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()
    results: list[tuple[str, str, str]] = []
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        weights = make_models(d)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        log = open(d / "server.log", "w")
        proc = subprocess.Popen([args.python, "-m", "model_viz.server", "--models-dir", str(d), "--port", str(port)],
                                stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        try:
            up = False
            for _ in range(60):
                if proc.poll() is not None:
                    break
                try:
                    urllib.request.urlopen(base + "/api/models", timeout=2).read()
                    up = True
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(0.5)
            for oid, desc, fn in OUTCOMES:
                if not up:
                    tail = (d / "server.log").read_text()[-200:].strip().replace("\n", " | ")
                    results.append((oid, desc, f"server did not start: {tail or 'no output'}"))
                    continue
                try:
                    fn(base, weights)
                    results.append((oid, desc, ""))
                except Fail as e:
                    results.append((oid, desc, str(e)))
                except Exception as e:  # noqa: BLE001
                    results.append((oid, desc, f"check error: {type(e).__name__}: {e}"))
        finally:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
            log.close()
    for oid, desc, err in results:
        print(f"{'FAIL' if err else 'PASS'} {oid} {desc}" + (f": {err}" if err else ""))
    passed = sum(1 for *_, e in results if not e)
    print(f"GOAL: {passed}/{len(results)}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
