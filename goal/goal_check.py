#!/usr/bin/env python3
"""Black-box check of the goal in GOAL.md. Standard library only, so it does not depend on
the code it judges.

    python3 goal/goal_check.py [--python PATH] [--gallery DIR]
        # PATH: interpreter that can import model_viz
        # DIR:  also save the renders and viewer HTML the checks fetched, so a human or an
        #       agent can OPEN them and judge them (the checks below cannot judge beauty)

Prints a PASS/FAIL line per outcome, then `GOAL: passed/total`. Exit status is 0 only when
every outcome passes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from collections import Counter
from pathlib import Path

STDS = {"m1": 0.02, "m2": 0.04, "m3": 0.06, "m4": 0.08, "m5": 0.10}
LAYERS = {"layer0.weight": (8, 8), "layer1.weight": (4, 8)}
GALLERY: Path | None = None
# One model with tensors that have known structure, to test that the picture shows it.
RICH = ("ramp", "spike", "ramp10", "bias")
SHARDS = {"model-00001-of-00002.safetensors": {"a.weight": (4, 4)}, "model-00002-of-00002.safetensors": {"b.weight": (2, 4)}}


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


def rich_tensors() -> dict[str, tuple[tuple[int, ...], list[float]]]:
    rng = random.Random(99)
    base = [0.05 * math.sin(i / 9) * math.cos(j / 13) + 0.01 * rng.gauss(0, 1) for i in range(128) for j in range(128)]
    spike = list(base)
    spike[77 * 128 + 53] += 2.0  # one outlier among 16384 weights
    return {"ramp": ((128, 128), base), "spike": ((128, 128), spike),
            "ramp10": ((128, 128), [v * 10 for v in base]), "bias": ((256,), [rng.gauss(0, 0.1) for _ in range(256)])}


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
    write_safetensors(d / "s1.safetensors", rich_tensors())
    rng2 = random.Random(7)
    wmap = {}
    for fname, ts in SHARDS.items():
        write_safetensors(d / fname, {n: (sh, [rng2.gauss(0, 0.05) for _ in range(sh[0] * sh[1])]) for n, sh in ts.items()})
        wmap.update({n: fname for n in ts})
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}))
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


# ---------------------------------------------------------------- png (stdlib decoder)
def decode_png(body: bytes) -> tuple[int, int, list[tuple[int, ...]]]:
    """8-bit, non-interlaced PNG -> (width, height, flat list of pixel tuples)."""
    need(body[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG")
    pos, idat, plte, hdr = 8, b"", None, None
    while pos + 8 <= len(body):
        ln, typ = struct.unpack(">I4s", body[pos:pos + 8])
        data = body[pos + 8:pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", data)
        elif typ == b"PLTE":
            plte = data
        elif typ == b"IDAT":
            idat += data
        elif typ == b"IEND":
            break
    need(hdr is not None, "PNG has no IHDR")
    w, h, depth, ctype, _, _, interlace = hdr
    need(depth == 8 and interlace == 0 and ctype in (0, 2, 3, 4, 6), "PNG must be 8-bit, non-interlaced")
    need(0 < w * h <= 4_000_000, f"PNG size {w}x{h} out of range")
    bpp = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ctype]
    raw = zlib.decompress(idat)
    stride, rows, prev = w * bpp, [], bytearray(w * bpp)
    for y in range(h):
        ft, line = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if ft == 1:
                line[i] = (line[i] + a) & 255
            elif ft == 2:
                line[i] = (line[i] + b) & 255
            elif ft == 3:
                line[i] = (line[i] + (a + b) // 2) & 255
            elif ft == 4:
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows.append(line)
        prev = line
    px: list[tuple[int, ...]] = []
    for line in rows:
        for x in range(w):
            t = tuple(line[x * bpp:(x + 1) * bpp])
            if ctype == 3:
                need(plte is not None, "indexed PNG without PLTE")
                t = tuple(plte[t[0] * 3:t[0] * 3 + 3])
            px.append(t)
    return w, h, px


def render(base: str, mid: str, tensor: str):
    _, ctype, body = get(base, f"/api/models/{mid}/render.png?tensor={tensor}", raw=True)
    need("image/png" in ctype, f"{tensor}: Content-Type {ctype!r}")
    if GALLERY is not None:
        (GALLERY / f"{mid}__{tensor}.png").write_bytes(body)
    return decode_png(body)


def ink(img) -> dict:
    """Describe the non-background pixels (background = the most common color)."""
    w, h, px = img
    cnt = Counter(px)
    bg = cnt.most_common(1)[0][0]
    quant = Counter()
    xs, ys = [], []
    for i, p in enumerate(px):
        if p != bg:
            quant[tuple(c >> 4 for c in p)] += 1
            xs.append(i % w)
            ys.append(i // w)
    n = sum(quant.values())
    top2 = sum(c for _, c in quant.most_common(2))
    return {"w": w, "h": h, "ink": n, "levels": len(quant), "top2": top2 / n if n else 1.0,
            "bw": (max(xs) - min(xs) + 1) if xs else 0, "bh": (max(ys) - min(ys) + 1) if ys else 0}


def diff_fraction(a, b) -> float:
    if a[:2] != b[:2]:
        return 1.0
    return sum(1 for p, q in zip(a[2], b[2]) if sum(abs(x - y) for x, y in zip(p, q)) > 24) / len(a[2])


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


def g9(base, w):
    pts = {t["name"]: t["points"] for t in get(base, "/api/models/s1/shape")["tensors"]}
    for n in RICH:
        need(n in pts, f"s1: no shape for {n}")
    need(len(pts["ramp"]) >= 1000, f"a 16384-weight tensor got only {len(pts['ramp'])} points; the shape must keep its structure")
    for k, axis in enumerate("xyz"):
        vals = [p[k] for p in pts["ramp"]]
        need(max(vals) > min(vals), f"ramp: every point has the same {axis}")
    need(len(pts["bias"]) >= 64 and len({tuple(p) for p in pts["bias"]}) >= 32, "a 1-D tensor collapsed to a few points")
    need(pts["spike"] != pts["ramp"], "one outlier weight (20x the rest) left the shape unchanged")


def g10(base, w):
    for name, min_levels, min_box in (("ramp", 8, 64), ("bias", 3, 16)):
        st = ink(render(base, "s1", name))
        need(st["w"] >= 256 and st["h"] >= 256, f"{name}: image is only {st['w']}x{st['h']}, need >= 256x256")
        need(st["bw"] >= min_box and st["bh"] >= min_box, f"{name}: drawn area is {st['bw']}x{st['bh']}, need >= {min_box}x{min_box} (a line is not a shape)")
        need(st["levels"] >= min_levels, f"{name}: only {st['levels']} distinct color levels, need >= {min_levels}")
        need(st["top2"] <= 0.8, f"{name}: {st['top2']:.0%} of the ink is two colors, need <= 80%")


def g11(base, w):
    ramp, spike, big = (render(base, "s1", n) for n in ("ramp", "spike", "ramp10"))
    d_spike, d_big = diff_fraction(ramp, spike), diff_fraction(ramp, big)
    need(d_spike >= 0.001, f"one outlier weight changed only {d_spike:.3%} of the picture, need >= 0.1%")
    need(d_big >= 0.002, f"the same weights x10 changed only {d_big:.3%} of the picture, need >= 0.2%; weight magnitude must be visible")


def viewer_text(base: str, path: str, with_scripts: bool = False) -> str:
    _, ctype, body = get(base, path, raw=True)
    need("text/html" in ctype, f"{path}: Content-Type {ctype!r}")
    text = body.decode("utf-8", "replace")
    if GALLERY is not None:
        (GALLERY / (path.strip("/").replace("/", "__") + ".html")).write_text(text)
    if with_scripts:
        for src in re.findall(r"""<script[^>]+src=["']([^"']+)["']""", text, flags=re.I)[:5]:
            if src.startswith("/") and not src.startswith("//"):
                text += "\n" + get(base, src, raw=True)[2].decode("utf-8", "replace")
    return text


def g12(base, w):
    index = viewer_text(base, "/view").lower()
    need("<style" in index or "stylesheet" in index, "/view has no CSS")
    need("/view/s1" in index or "/view/" in index, "/view does not link to a per-model page")
    page = viewer_text(base, "/view/s1", with_scripts=True)
    need("<style" in page.lower() or "stylesheet" in page.lower(), "/view/s1 has no CSS")
    for n in RICH:
        need(n in page, f"/view/s1 does not show tensor {n}")
    need("render.png" in page, "/view/s1 does not show the tensor renders")


def g13(base, w):
    page = viewer_text(base, "/view/s1", with_scripts=True).lower()
    need("<canvas" in page, "no <canvas>: the viewer is not drawing a 3D scene")
    need("webgl" in page or "three" in page, "no WebGL / three.js: the viewer is not 3D")
    need(any(k in page for k in ("pointerdown", "mousedown", "orbitcontrols", "wheel")), "no pointer handling: the 3D view cannot be rotated")


def g14(base, w):
    ids = {m.get("id"): m for m in get(base, "/api/models")}
    need("model" in ids, "sharded checkpoint (model.safetensors.index.json + shards) is not listed as one model 'model'")
    need(ids["model"].get("tensor_count") == 2, f"model: tensor_count {ids['model'].get('tensor_count')}, expected 2")
    need(not any("-of-" in str(i) for i in ids), "shard files are listed as separate models")
    rows = get(base, "/api/models/model/tensors")
    need([r["name"] for r in rows] == ["a.weight", "b.weight"], f"tensors: {[r['name'] for r in rows]}")


OUTCOMES = [
    ("G1", "lists safetensors models", g1), ("G2", "per-tensor statistics", g2),
    ("G3", "3D shape from weights", g3), ("G4", "tensor shape renders to PNG", g4),
    ("G5", "browser viewer page", g5), ("G6", "GGUF files", g6),
    ("G7", "hostile files rejected, server survives", g7), ("G8", "shape/benchmark correlation", g8),
    ("G9", "shape keeps weight structure", g9), ("G10", "render is a legible picture", g10),
    ("G11", "render shows outliers and magnitude", g11), ("G12", "styled viewer with per-model pages", g12),
    ("G13", "viewer is interactive 3D", g13), ("G14", "sharded checkpoints are one model", g14),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--gallery", help="directory to save fetched renders and viewer HTML for visual review")
    args = ap.parse_args()
    global GALLERY
    if args.gallery:
        GALLERY = Path(args.gallery)
        GALLERY.mkdir(parents=True, exist_ok=True)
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
