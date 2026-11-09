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

import synth

STDS = {"m1": 0.02, "m2": 0.04, "m3": 0.06, "m4": 0.08, "m5": 0.10}
LAYERS = {"layer0.weight": (8, 8), "layer1.weight": (4, 8)}
GALLERY: Path | None = None
FIX: dict = {}  # expectations computed while the fixture files are written
N_CORR = 12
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
    bench.update(make_extra_models(d))
    (d / "benchmarks.json").write_text(json.dumps(bench))
    return weights


# ---------------------------------------------------------------- fixtures for G15-G23
def stats_of(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    mean = sum(vals) / n
    return {"mean": mean, "std": math.sqrt(sum((v - mean) ** 2 for v in vals) / n),
            "l2_norm": math.sqrt(sum(v * v for v in vals)), "zero_fraction": sum(1 for v in vals if v == 0) / n}


def make_extra_models(d: Path) -> dict:
    FIX.clear()
    # G15: one GGUF with one tensor per ggml type; expected stats come from the reference decoders.
    rng = random.Random(5150)
    vals = [rng.gauss(0, 0.05) for _ in range(8 * 64)]
    tensors, FIX["quants"] = [], {}
    for gtype in ("F32", "F16", "BF16", "Q8_0", "Q4_0"):
        raw = synth.CODECS[gtype][0](vals)
        tensors.append((f"t_{gtype.lower()}", (8, 64), gtype, raw))
        FIX["quants"][f"t_{gtype.lower()}"] = (gtype, stats_of(synth.CODECS[gtype][1](raw)))
    synth.write_gguf_tensors(d / "quants.gguf", "test", tensors)
    # G16: FP8 safetensors with hand-picked codes.
    entries, FIX["fp8"] = [], {}
    for dtype, (codes, expect) in synth.FP8.items():
        name = dtype.lower().replace("f8_", "")
        entries.append((name, dtype, (len(codes),), bytes(codes)))
        FIX["fp8"][name] = (dtype, stats_of(expect))
    synth.write_safetensors_raw(d / "fp8.safetensors", entries)
    # G17-G21: one model in four forms (F32 safetensors, Q8_0 GGUF, Q4_0 GGUF, x10) and an
    # unrelated model with the same statistics whose outlier channels and directions differ.
    a = synth.family_weights(4242)
    FIX["fam_a"] = a
    synth.write_family_safetensors(d / "fam_a.safetensors", a)
    synth.write_family_gguf(d / "fam_a_q8.gguf", a, "Q8_0")
    synth.write_family_gguf(d / "fam_a_q4.gguf", a, "Q4_0")
    synth.write_family_safetensors(d / "fam_a10.safetensors", synth.scaled(a, 10.0))
    synth.write_family_safetensors(d / "fam_b.safetensors", synth.family_weights(777))
    # G22-G23: N_CORR models. bench_k follows the tail weight (kurtosis); bench_size follows
    # log10(parameter count), and the models' std also falls with it, so std and bench_size
    # correlate strongly without std explaining anything once size is controlled for.
    nrng, bench = random.Random(31337), {}
    for k in range(N_CORR):
        layers, h = 1 + k % 4, 32
        params = synth.param_count(layers, h)
        std = (0.2 - 0.08 * (math.log10(params) - 3.9)) * (1 + 0.03 * nrng.gauss(0, 1))
        p = 0.002 * ((k * 5) % 12)
        synth.write_family_safetensors(d / f"corr{k:02d}.safetensors",
                                       synth.family_weights(9000 + k, layers, h, std, p, outlier_cols=0))
        bench[f"corr{k:02d}"] = {"bench_k": 40 + 1500 * p + nrng.gauss(0, 0.5),
                                 "bench_size": 20 * math.log10(params) + nrng.gauss(0, 0.3)}
    return bench


def close_stats(row: dict, exp: dict, label: str) -> None:
    for k in ("std", "l2_norm"):
        need(abs(row[k] - exp[k]) <= 0.02 * exp[k] + 1e-9, f"{label}: {k} {row[k]!r}, expected {exp[k]:.6g}")
    need(abs(row["mean"] - exp["mean"]) <= 0.02 * exp["std"] + 1e-9, f"{label}: mean {row['mean']!r}, expected {exp['mean']:.6g}")
    need(abs(row["zero_fraction"] - exp["zero_fraction"]) <= 1e-6, f"{label}: zero_fraction {row['zero_fraction']!r}")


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


def tensor_rows(base: str, mid: str) -> dict[str, dict]:
    return {r["name"]: r for r in get(base, f"/api/models/{mid}/tensors")}


def g15(base, w):
    rows = tensor_rows(base, "quants")
    for name, (gtype, exp) in FIX["quants"].items():
        need(name in rows, f"quants: tensor {name} missing")
        need(rows[name]["dtype"] == gtype, f"{name}: dtype {rows[name]['dtype']!r}, expected {gtype!r}")
        close_stats(rows[name], exp, f"{name} ({gtype})")
    need(len(get(base, "/api/models/quants/shape")["tensors"]) == len(FIX["quants"]), "no shape for a quantized tensor")
    _, ctype, body = get(base, "/api/models/quants/render.png?tensor=t_q4_0", raw=True)
    need("image/png" in ctype and body[:4] == b"\x89PNG", "a Q4_0 tensor does not render")


def g16(base, w):
    rows = tensor_rows(base, "fp8")
    for name, (dtype, exp) in FIX["fp8"].items():
        need(name in rows, f"fp8: tensor {name} missing")
        need(rows[name]["dtype"] == dtype, f"{name}: dtype {rows[name]['dtype']!r}, expected {dtype!r}")
        close_stats(rows[name], exp, f"{name} ({dtype})")


FP_ROLES = {"embed", "norm", "attn_q", "attn_k", "attn_v", "attn_o", "ffn_gate", "ffn_up", "ffn_down", "output", "other"}


def fingerprint(base: str, mid: str) -> dict:
    return get(base, f"/api/models/{mid}/fingerprint")


def finite_list(xs, n=None) -> bool:
    return isinstance(xs, list) and (n is None or len(xs) == n) and all(isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def g17(base, w):
    a = fingerprint(base, "fam_a")
    need(isinstance(a.get("version"), int), "no integer version")
    need(finite_list(a.get("vector")) and len(a["vector"]) >= 16, "vector must be a list of at least 16 finite numbers")
    expect = [(layer, role) for layer, role, _, _ in FIX["fam_a"]]
    got = a.get("tensors")
    need(isinstance(got, list) and len(got) == len(expect), f"expected {len(expect)} tensor entries, got {len(got) if isinstance(got, list) else got!r}")
    need([t.get("name") for t in got] == [synth.hf_name(layer, role) for layer, role in expect], "tensor names/order differ from the file")
    need([(t.get("layer"), t.get("role")) for t in got] == expect, "layer/role not derived from the tensor names (HF style): "
         f"{[(t.get('layer'), t.get('role')) for t in got][:4]}")
    for t, (_, _, shape, vals) in zip(got, FIX["fam_a"]):
        dsc = t.get("descriptors") or {}
        for k in ("rms", "kurtosis", "outlier_fraction"):
            need(isinstance(dsc.get(k), (int, float)) and math.isfinite(dsc[k]), f"{t['name']}: descriptor {k} missing or not finite")
        true_rms = math.sqrt(sum(v * v for v in vals) / len(vals))
        need(abs(dsc["rms"] - true_rms) <= 0.05 * true_rms, f"{t['name']}: rms {dsc['rms']:.5g}, weights have {true_rms:.5g}")
        need(0 <= dsc["outlier_fraction"] <= 1, f"{t['name']}: outlier_fraction {dsc['outlier_fraction']}")
        sd = dsc.get("spectral_decay")
        need(sd is None if len(shape) == 1 else (isinstance(sd, (int, float)) and math.isfinite(sd)),
             f"{t['name']}: spectral_decay must be a number for 2-D tensors and null for 1-D, got {sd!r}")
        need(finite_list(t.get("profile"), 32), f"{t['name']}: profile must be 32 finite numbers (position-aware, e.g. per-channel norms)")
    # The same model as a llama.cpp GGUF has different tensor names but the same layers and roles.
    q = fingerprint(base, "fam_a_q8")
    need([(t["layer"], t["role"]) for t in q["tensors"]] == expect, "GGUF names (blk.N.attn_q.weight ...) did not map to the same layers and roles")
    b = fingerprint(base, "fam_b")
    need(len(a["vector"]) == len(q["vector"]) == len(b["vector"]), "vector length differs between models with the same structure")
    need(fingerprint(base, "fam_a") == a, "fingerprint is not deterministic")
    need(a["vector"] != b["vector"], "different weights gave the same fingerprint")


def distance_fn(base: str):
    m = get(base, "/api/analysis/distances")
    ids, mat = m.get("models"), m.get("matrix")
    need(isinstance(ids, list) and isinstance(mat, list) and len(mat) == len(ids) and all(len(r) == len(ids) for r in mat),
         "expected {models: [...], matrix: NxN}")
    for i in range(len(ids)):
        need(all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in mat[i]), "distances must be finite and >= 0")
        need(mat[i][i] == 0, f"distance from {ids[i]} to itself is {mat[i][i]}")
        for j in range(i):
            need(abs(mat[i][j] - mat[j][i]) <= 1e-9 * (1 + abs(mat[i][j])), "distance matrix is not symmetric")
    def d(x: str, y: str) -> float:
        need(x in ids and y in ids, f"{x} or {y} missing from /api/analysis/distances models")
        return mat[ids.index(x)][ids.index(y)]
    return d


def g18(base, w):
    d = distance_fn(base)
    ab, q8, q4, x10 = d("fam_a", "fam_b"), d("fam_a", "fam_a_q8"), d("fam_a", "fam_a_q4"), d("fam_a", "fam_a10")
    need(ab > 0, "two different models are at distance 0")
    need(q8 < 0.25 * ab, f"a Q8_0 copy is {q8:.4g} from its original but an unrelated model is {ab:.4g}; need < 25%")
    need(q4 < 0.6 * ab, f"a Q4_0 copy is {q4:.4g} from its original but an unrelated model is {ab:.4g}; need < 60%")
    need(x10 > 2 * q8, f"the same weights x10 are {x10:.4g} away, only {x10 / max(q8, 1e-12):.1f}x a Q8_0 copy; magnitude must matter")


def sculpture(base: str, mid: str) -> dict:
    s = get(base, f"/api/models/{mid}/sculpture")
    v, f, c, lov = (s.get(k) for k in ("vertices", "faces", "colors", "layer_of_vertex"))
    need(s.get("layers") == 2, f"layers {s.get('layers')!r}, expected 2")
    need(isinstance(v, list) and isinstance(f, list) and isinstance(c, list) and isinstance(lov, list), "need vertices, faces, colors, layer_of_vertex")
    need(len(v) == len(c) == len(lov), "vertices, colors and layer_of_vertex must have the same length")
    need(0 < len(v) <= 200_000 and 12 * 2 <= len(f) <= 400_000, f"{len(v)} vertices and {len(f)} faces; need <= 200000 / 400000 and >= 24 faces")
    need(all(finite_list(p, 3) for p in v), "bad vertex")
    need(all(finite_list(p, 3) and all(0 <= x <= 1 for x in p) for p in c), "colors must be [r, g, b] in 0..1")
    need(all(isinstance(t, list) and len(t) == 3 and all(isinstance(i, int) and 0 <= i < len(v) for i in t) and len(set(t)) == 3 for t in f), "bad face")
    zs: dict[int, list[float]] = {}
    for p, layer in zip(v, lov):
        need(isinstance(layer, int), "layer_of_vertex must hold integers (-1 for parts that belong to no layer)")
        if layer >= 0:
            zs.setdefault(layer, []).append(p[2])
    need(sorted(zs) == [0, 1], f"layers present: {sorted(zs)}")
    need(all(len(z) >= 64 for z in zs.values()), "a layer has fewer than 64 vertices: that is a box, not a shape")
    means = [sum(zs[i]) / len(zs[i]) for i in (0, 1)]
    need(means[0] < means[1], "layers must be ordered along +z: layer 0 below layer 1")
    return s


def sculpt_dist(a: dict, b: dict) -> float:
    need(len(a["vertices"]) == len(b["vertices"]), "models with the same structure must give meshes with the same vertex count")
    return sum(math.dist(p, q) for p, q in zip(a["vertices"], b["vertices"])) / len(a["vertices"])


def g19(base, w):
    for mid in ("fam_a", "fam_a_q8"):
        sculpture(base, mid)
    need(sculpture(base, "fam_a") == sculpture(base, "fam_a"), "sculpture is not deterministic")


def g20(base, w):
    a, q8, q4, b, x10 = (sculpture(base, m) for m in ("fam_a", "fam_a_q8", "fam_a_q4", "fam_b", "fam_a10"))
    ab, aq8, aq4, a10 = sculpt_dist(a, b), sculpt_dist(a, q8), sculpt_dist(a, q4), sculpt_dist(a, x10)
    need(ab > 0, "two different models gave the same sculpture")
    need(aq8 < 0.5 * ab, f"Q8_0 copy {aq8:.4g} from its original vs {ab:.4g} for an unrelated model; need < 50%")
    need(aq4 < 0.8 * ab, f"Q4_0 copy {aq4:.4g} from its original vs {ab:.4g} for an unrelated model; need < 80%")
    need(a10 > 2 * aq8, f"the same weights x10 are only {a10:.4g} away (Q8_0 copy: {aq8:.4g}); the sculpture must not normalize magnitude away")


def g21(base, w):
    page = viewer_text(base, "/view/fam_a", with_scripts=True).lower()
    need("/sculpture" in page, "/view/fam_a does not load /api/models/<id>/sculpture")
    need("<canvas" in page and ("webgl" in page or "three" in page), "no <canvas> with WebGL showing the sculpture")
    need(any(k in page for k in ("pointerdown", "mousedown", "orbitcontrols", "wheel")), "no pointer handling: the sculpture cannot be rotated")


def corr_rows(base: str) -> dict:
    rows = get(base, "/api/analysis/correlation")
    need(isinstance(rows, list), "expected a JSON list")
    for r in rows:
        for k in ("p_value", "q_value", "partial_pearson"):
            need(k in r, f"({r.get('descriptor')}, {r.get('benchmark')}): missing {k}")
        for k in ("p_value", "q_value"):
            need(r[k] is None or 0 <= r[k] <= 1, f"{k} {r[k]!r} is not a probability")
    return {(r["descriptor"], r["benchmark"]): r for r in rows}


def g22(base, w):
    rows = corr_rows(base)
    for key in (("kurtosis", "bench_k"), ("std", "bench_size")):
        need(key in rows, f"no {key} row (descriptors 'kurtosis' and 'std' are required)")
        need(rows[key]["n"] == N_CORR, f"{key}: n={rows[key]['n']}, expected {N_CORR}")
    k = rows[("kurtosis", "bench_k")]
    need(k["partial_pearson"] is not None and k["partial_pearson"] > 0.8, f"(kurtosis, bench_k) partial_pearson={k['partial_pearson']}, expected > 0.8")
    need(k["p_value"] < 0.01 and k["q_value"] < 0.05, f"(kurtosis, bench_k) p={k['p_value']} q={k['q_value']}; need p < 0.01 and q < 0.05")
    s = rows[("std", "bench_size")]
    need(abs(s["pearson"]) > 0.8, f"(std, bench_size) pearson={s['pearson']}: the size confound should be visible in the raw correlation")
    need(s["partial_pearson"] is not None and abs(s["partial_pearson"]) < 0.6,
         f"(std, bench_size) partial_pearson={s['partial_pearson']}: std only tracks model size; controlling for log10(parameters) must remove it (< 0.6)")


def g23(base, w):
    rows = get(base, "/api/analysis/mantel")
    need(isinstance(rows, list), "expected a JSON list")
    by = {r.get("benchmark"): r for r in rows}
    for bench in ("bench_k", "bench_size"):
        need(bench in by, f"no row for {bench}")
        r = by[bench]
        need(r.get("n") == N_CORR, f"{bench}: n={r.get('n')}, expected {N_CORR}")
        need(isinstance(r.get("r"), (int, float)) and -1 <= r["r"] <= 1, f"{bench}: r={r.get('r')!r}")
        need(isinstance(r.get("p_value"), (int, float)) and 0 <= r["p_value"] <= 1, f"{bench}: p_value={r.get('p_value')!r}")
        need(isinstance(r.get("permutations"), int) and r["permutations"] >= 999, f"{bench}: permutations={r.get('permutations')!r}, need >= 999")


OUTCOMES = [
    ("G1", "lists safetensors models", g1), ("G2", "per-tensor statistics", g2),
    ("G3", "3D shape from weights", g3), ("G4", "tensor shape renders to PNG", g4),
    ("G5", "browser viewer page", g5), ("G6", "GGUF files", g6),
    ("G7", "hostile files rejected, server survives", g7), ("G8", "shape/benchmark correlation", g8),
    ("G9", "shape keeps weight structure", g9), ("G10", "render is a legible picture", g10),
    ("G11", "render shows outliers and magnitude", g11), ("G12", "styled viewer with per-model pages", g12),
    ("G13", "viewer is interactive 3D", g13), ("G14", "sharded checkpoints are one model", g14),
    ("G15", "GGUF quantized types (Q8_0, Q4_0, BF16, F16) are dequantized", g15), ("G16", "FP8 safetensors are decoded", g16),
    ("G17", "per-layer, per-role fingerprint", g17), ("G18", "quantized copies stay near the original", g18),
    ("G19", "whole-model sculpture mesh", g19), ("G20", "sculpture is stable under quantization and shows magnitude", g20),
    ("G21", "viewer shows the whole-model sculpture in 3D", g21), ("G22", "correlation controls for model size", g22),
    ("G23", "shape distance vs benchmark distance (Mantel)", g23),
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
