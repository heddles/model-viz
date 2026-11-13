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
import atexit
import json
import math
import os
import random
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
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
PYTHON = sys.executable  # set from --python; G24 starts its own servers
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
    # G31: NVFP4, the same packed weights and group scales stored the compressed-tensors way
    # (weight_packed, divide by weight_global_scale) and the ModelOpt way (U8 weight, multiply by
    # weight_scale_2). The two global scales differ, so mixing the conventions changes the stats.
    frng, FIX["nvfp4"] = random.Random(2468), {}
    rows, cols = 8, 64
    packed = bytes(frng.randrange(256) for _ in range(rows * cols // 2))
    scales = bytes((frng.randrange(5, 10) << 3) | frng.randrange(8) for _ in range(rows * cols // 16))
    gscale = struct.pack("<f", 4.0)
    m_ct, m_mo = "ct.layers.0.mlp.down_proj", "mo.layers.0.mlp.down_proj"
    synth.write_safetensors_raw(d / "nvfp4.safetensors", [
        (f"{m_ct}.weight_packed", "U8", (rows, cols // 2), packed),
        (f"{m_ct}.weight_scale", "F8_E4M3", (rows, cols // 16), scales),
        (f"{m_ct}.weight_global_scale", "F32", (1,), gscale),
        (f"{m_ct}.input_global_scale", "F32", (1,), struct.pack("<f", 2.0)),
        (f"{m_mo}.weight", "U8", (rows, cols // 2), packed),
        (f"{m_mo}.weight_scale", "F8_E4M3", (rows, cols // 16), scales),
        (f"{m_mo}.weight_scale_2", "F32", (), gscale),
        ("ln.weight", "F32", (cols,), synth.enc_f32([1.0 + 0.01 * i for i in range(cols)])),
    ])
    FIX["nvfp4"][f"{m_ct}.weight"] = stats_of(synth.nvfp4_values(packed, scales, rows, cols, 1 / 4.0))
    FIX["nvfp4"][f"{m_mo}.weight"] = stats_of(synth.nvfp4_values(packed, scales, rows, cols, 4.0))
    # G32: MXFP8, FP8 E4M3 weights with one E8M0 scale byte per 32 inputs (ModelOpt layout).
    codes = bytes(frng.choice([c for c in range(256) if c & 0x7F != 0x7F]) for _ in range(rows * cols))
    escales = bytes(frng.randrange(118, 128) for _ in range(rows * cols // 32))
    synth.write_safetensors_raw(d / "mxfp8.safetensors", [
        ("mx.layers.0.mlp.up_proj.weight", "F8_E4M3", (rows, cols), codes),
        ("mx.layers.0.mlp.up_proj.weight_scale", "U8", (rows, cols // 32), escales),
    ])
    FIX["mxfp8"] = {"mx.layers.0.mlp.up_proj.weight": stats_of(synth.mxfp8_values(codes, escales, rows, cols))}
    # G33: a well-formed file with one tensor the server does not decode (U16 integer data).
    synth.write_safetensors_raw(d / "partial.safetensors", [
        ("p.ok.weight", "F32", (4, 4), synth.enc_f32([0.1 * i for i in range(16)])),
        ("p.odd.codes", "U16", (8,), struct.pack("<8H", *range(8))),
    ])
    FIX["partial_ok"] = stats_of([0.1 * i for i in range(16)])
    # G34: a sharded checkpoint whose index names a shard in a subdirectory and a shard that is
    # missing, as real Hugging Face repos do; and one whose index points outside the directory.
    (d / "sub").mkdir(exist_ok=True)
    srng = random.Random(97)
    deep = {"deep-00001-of-00003.safetensors": ["d.a.weight"], "sub/deep-extra.safetensors": ["d.b.weight"],
            "deep-00003-of-00003.safetensors": ["d.c.weight"]}
    FIX["deep"] = {}
    for fname, names in deep.items():
        vals = {n: [srng.gauss(0, 0.05) for _ in range(16)] for n in names}
        if fname != "deep-00003-of-00003.safetensors":  # the missing shard
            write_safetensors(d / fname, {n: ((4, 4), v) for n, v in vals.items()})
            FIX["deep"].update({n: stats_of(v) for n, v in vals.items()})
    (d / "deep.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {n: f for f, ns in deep.items() for n in ns}}))
    outside = Path(tempfile.mkdtemp(dir=d.parent))  # a real file the index tries to reach
    atexit.register(shutil.rmtree, outside, True)
    write_safetensors(outside / "outside.safetensors", {"e.weight": ((2, 2), [1.0, 2.0, 3.0, 4.0])})
    (d / "esc.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {"e.weight": f"../{outside.name}/outside.safetensors"}}))
    # G25: a model with one known ridge and one known step.
    synth.write_family_safetensors(d / "feat.safetensors", feature_weights())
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


def get(base: str, path: str, ok: tuple[int, ...] = (200,), raw: bool = False, timeout: float = 15):
    try:
        with urllib.request.urlopen(base + path, timeout=timeout) as r:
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


def g31(base, w):
    rows = tensor_rows(base, "nvfp4")
    for name, exp in FIX["nvfp4"].items():
        need(name in rows, f"nvfp4: no row {name!r} (the packed weight and its scales are one tensor); rows: {sorted(rows)}")
        need(rows[name]["dtype"] == "NVFP4", f"{name}: dtype {rows[name]['dtype']!r}, expected 'NVFP4'")
        need(rows[name]["shape"] == [8, 64], f"{name}: shape {rows[name]['shape']}, expected the unpacked [8, 64]")
        close_stats(rows[name], exp, f"{name} (NVFP4)")
    folded = [n for n in rows if n.endswith((".weight_packed", ".weight_scale", ".weight_global_scale", ".weight_scale_2"))]
    need(not folded, f"nvfp4: scale or packed tensors listed on their own: {folded}")
    need("ct.layers.0.mlp.down_proj.input_global_scale" in rows and "ln.weight" in rows,
         "nvfp4: tensors that are not part of a packed weight must still be listed")
    shaped = {t["name"] for t in get(base, "/api/models/nvfp4/shape")["tensors"]}
    need(set(FIX["nvfp4"]) <= shaped, f"nvfp4: no shape for the NVFP4 weights ({sorted(shaped)})")


def g32(base, w):
    rows = tensor_rows(base, "mxfp8")
    for name, exp in FIX["mxfp8"].items():
        need(name in rows, f"mxfp8: no row {name!r}; rows: {sorted(rows)}")
        need(rows[name]["dtype"] == "MXFP8", f"{name}: dtype {rows[name]['dtype']!r}, expected 'MXFP8'")
        close_stats(rows[name], exp, f"{name} (MXFP8)")
    need(not [n for n in rows if n.endswith(".weight_scale")], "mxfp8: the E8M0 scale tensor is listed on its own")


def g33(base, w):
    ids = {m.get("id"): m for m in get(base, "/api/models")}
    need("partial" in ids, "a file with one undecodable tensor is not listed")
    need(not ids["partial"].get("error"), f"partial: the whole model is an error ({ids['partial'].get('error')!r}); one tensor should be")
    need(ids["partial"].get("tensor_count") == 2, f"partial: tensor_count {ids['partial'].get('tensor_count')}, expected 2")
    rows = tensor_rows(base, "partial")
    need("p.odd.codes" in rows and rows["p.odd.codes"].get("error"), "partial: the U16 tensor is not listed with an 'error'")
    need(rows["p.odd.codes"].get("dtype") == "U16", f"partial: dtype {rows['p.odd.codes'].get('dtype')!r}, expected the stored 'U16'")
    need("p.ok.weight" in rows and not rows["p.ok.weight"].get("error"), "partial: the decodable tensor is missing or has an error")
    close_stats(rows["p.ok.weight"], FIX["partial_ok"], "p.ok.weight")
    shaped = {t["name"] for t in get(base, "/api/models/partial/shape")["tensors"]}
    need("p.ok.weight" in shaped, "partial: /shape fails or drops the decodable tensor")
    _, ctype, body = get(base, "/api/models/partial/render.png?tensor=p.ok.weight", raw=True)
    need("image/png" in ctype and body[:4] == b"\x89PNG", "partial: the decodable tensor does not render")
    get(base, "/api/models/partial/render.png?tensor=p.odd.codes", ok=tuple(range(400, 500)), raw=True)


def g34(base, w):
    ids = {m.get("id"): m for m in get(base, "/api/models")}
    need("deep" in ids, "a sharded checkpoint with a shard in a subdirectory and a missing shard is not listed as 'deep'")
    need(not ids["deep"].get("error"), f"deep: the whole model is an error ({ids['deep'].get('error')!r}); the missing shard's tensors should be")
    need(ids["deep"].get("tensor_count") == 3, f"deep: tensor_count {ids['deep'].get('tensor_count')}, expected 3 (from the index)")
    stray = [i for i in ids if str(i).startswith("deep-") or str(i) in ("deep-extra", "sub/deep-extra")]
    need(not stray, f"shard files are listed as models: {stray}")
    rows = tensor_rows(base, "deep")
    for name, exp in FIX["deep"].items():
        need(name in rows and not rows[name].get("error"), f"deep: {name} missing or an error: {rows.get(name)}")
        close_stats(rows[name], exp, f"deep {name}")
    need("d.c.weight" in rows and "missing" in str(rows["d.c.weight"].get("error", "")).lower(),
         f"deep: the tensor in the missing shard should be listed with an error naming the missing shard: {rows.get('d.c.weight')}")
    if "esc" in ids:
        need(ids["esc"].get("error"), "esc: an index naming ../outside.safetensors was accepted")
        get(base, "/api/models/esc/tensors", ok=tuple(range(400, 500)))
    need(len(get(base, "/api/models")) >= len(STDS), "server stopped listing models after a hostile index")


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


# ---------------------------------------------------------------- the terrain (G19-G21)
TERRAIN_BINS = 64


def expected_terrain(ws: synth.Weights) -> list[list[float]]:
    """The terrain heights GOAL.md defines, computed from the weights the fixture wrote."""
    hidden = next(shape[-1] for _, role, shape, _ in ws if role == "embed")
    bins = min(TERRAIN_BINS, hidden)
    edges = [b * hidden // bins for b in range(bins + 1)]
    acc: dict[int, tuple[list[float], list[int]]] = {}
    for layer, role, shape, vals in ws:
        if layer is None or len(shape) < 2 or hidden not in shape:
            continue
        cand = [i for i, n in enumerate(shape) if n == hidden]
        axis = 0 if role in ("attn_o", "ffn_down") and 0 in cand else (1 if 1 in cand else cand[0])
        rows, cols = shape
        s, n = acc.setdefault(layer, ([0.0] * hidden, [0] * hidden))
        for i in range(rows):
            for j in range(cols):
                c = j if axis == 1 else i
                s[c] += vals[i * cols + j] ** 2
                n[c] += 1
    out = []
    for layer in sorted(acc):
        s, n = acc[layer]
        out.append([math.log10(max(math.sqrt(sum(s[edges[b]:edges[b + 1]]) / sum(n[edges[b]:edges[b + 1]])), 1e-12))
                    for b in range(bins)])
    return out


def quantized(ws: synth.Weights, quant: str) -> synth.Weights:
    """What a reader must see after dequantizing write_family_gguf(ws, quant)."""
    enc, dec = synth.CODECS[quant]
    return [(layer, role, shape, vals if role == "norm" else dec(enc(vals))) for layer, role, shape, vals in ws]


def terrain(base: str, mid: str) -> list[list[float]]:
    t = get(base, f"/api/models/{mid}/terrain")
    need(isinstance(t, dict), "expected a JSON object")
    need(t.get("hidden") == 64, f"{mid}: hidden {t.get('hidden')!r}, expected 64 (the token embedding width)")
    need(t.get("bins") == 64, f"{mid}: bins {t.get('bins')!r}, expected min(64, hidden) = 64")
    need(t.get("layers") == [0, 1], f"{mid}: layers {t.get('layers')!r}, expected [0, 1] (one row per layer, in order)")
    h = t.get("heights")
    need(isinstance(h, list) and len(h) == 2 and all(finite_list(r, 64) for r in h), f"{mid}: heights must be 2 rows of 64 finite numbers")
    return h


def max_err(got: list[list[float]], exp: list[list[float]]) -> float:
    return max(abs(x - y) for rg, re_ in zip(got, exp) for x, y in zip(rg, re_))


def mean_diff(a: list[list[float]], b: list[list[float]]) -> float:
    return sum(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb)) / sum(len(r) for r in a)


def g19(base, w):
    exp = expected_terrain(FIX["fam_a"])
    got = terrain(base, "fam_a")
    err = max_err(got, exp)
    need(err <= 1e-3, f"fam_a heights are off by up to {err:.3g} decades from log10 RMS per (layer, channel bin); see GOAL.md 'terrain'")
    q8 = terrain(base, "fam_a_q8")
    err = max_err(q8, expected_terrain(quantized(FIX["fam_a"], "Q8_0")))
    need(err <= 2e-3, f"the same model as a Q8_0 GGUF (llama.cpp names, GGUF dimension order) is off by {err:.3g} decades")
    need(terrain(base, "fam_a") == got, "terrain is not deterministic")


def g20(base, w):
    a, q8, q4, b, x10 = (terrain(base, m) for m in ("fam_a", "fam_a_q8", "fam_a_q4", "fam_b", "fam_a10"))
    ab, aq8, aq4 = mean_diff(a, b), mean_diff(a, q8), mean_diff(a, q4)
    need(ab > 0.05, f"an unrelated model with the same statistics differs by only {ab:.4g} decades on average")
    need(aq8 < 0.05 * ab, f"a Q8_0 copy differs by {aq8:.4g}, an unrelated model by {ab:.4g}; need < 5%")
    need(aq4 < 0.15 * ab, f"a Q4_0 copy differs by {aq4:.4g}, an unrelated model by {ab:.4g}; need < 15%")
    shift = [y - x for ra, rb in zip(a, x10) for x, y in zip(ra, rb)]
    need(all(abs(d - 1) <= 1e-3 for d in shift), f"weights x10 must raise every height by exactly 1 (log10); got {min(shift):.4g}..{max(shift):.4g}")
    ridge = max(max(r) - sorted(r)[len(r) // 2] for r in a)
    need(ridge >= 0.4, f"the outlier input channels rise only {ridge:.3g} decades above the median: they must stand out as ridges")


def g21(base, w):
    page = viewer_text(base, "/view/fam_a", with_scripts=True).lower()
    need("/terrain" in page, "/view/fam_a does not load /api/models/<id>/terrain")
    need("/sculpture" not in page, "/view/fam_a still loads the old sculpture; the terrain replaces it")
    need("<canvas" in page and ("webgl" in page or "three" in page), "no <canvas> with WebGL showing the terrain")
    need(any(k in page for k in ("pointerdown", "mousedown", "orbitcontrols", "wheel")), "no pointer handling: the terrain cannot be rotated")
    need("/compare" in viewer_text(base, "/view").lower(), "/view has no link to /compare (two terrains side by side)")
    cmp_page = viewer_text(base, "/compare?a=fam_a&b=fam_b", with_scripts=True).lower()
    need("/terrain" in cmp_page and "<canvas" in cmp_page, "/compare?a=..&b=.. does not show two terrains")


# ---------------------------------------------------------------- G24: speed on a big model
BIG_HIDDEN, BIG_LAYERS = 2048, 24
BIG_ROLES = (("attn_q", (1, 1)), ("attn_output", (1, 1)), ("ffn_up", (4, 1)), ("ffn_down", (1, 4)))


def write_big_gguf(path: Path) -> list[tuple[str, int, int]]:
    """A ~1 GB Q8_0 GGUF whose weights are all zero blocks, written as a sparse file: cheap to
    make, but reading every weight takes seconds. Returns (name, data offset, bytes) per tensor."""
    h = BIG_HIDDEN
    tensors = [(f"blk.{L}.{role}.weight", (a * h, b * h)) for L in range(BIG_LAYERS) for role, (a, b) in BIG_ROLES]
    tensors.append(("token_embd.weight", (2 * h, h)))
    infos, layout, offset = b"", [], 0
    for name, shape in tensors:
        size = synth.numel(shape) // 32 * 34
        infos += synth._gstr(name) + struct.pack("<I", 2) + b"".join(struct.pack("<Q", d) for d in reversed(shape))
        infos += struct.pack("<IQ", synth.GGML_TYPES["Q8_0"], offset)
        layout.append((name, offset, size))
        offset += size + (-size % 32)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1) + synth._gstr("general.architecture") + struct.pack("<I", 8) + synth._gstr("llama")
    head += infos
    head += b"\0" * (-len(head) % 32)
    with path.open("wb") as f:
        f.write(head)
        f.truncate(len(head) + offset)
    return [(n, len(head) + o, s) for n, o, s in layout]


def start_server(python: str, models: Path, cache: Path, log_path: Path):
    """Start model_viz.server on a free port; returns (process, base URL, log file) once it answers."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = open(log_path, "a")
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "MODEL_VIZ_CACHE": str(cache)}
    proc = subprocess.Popen([python, "-m", "model_viz.server", "--models-dir", str(models), "--port", str(port)],
                            stdout=log, stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{port}"
    for _ in range(60):
        if proc.poll() is not None:
            break
        try:
            urllib.request.urlopen(base + "/api/models", timeout=2).read()
            return proc, base, log
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    stop_server(proc, log)
    return None, base, None


def stop_server(proc, log) -> None:
    proc.terminate()
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        proc.kill()
    if log:
        log.close()


def timed(base: str, path: str, timeout: float = 600, raw: bool = False):
    t = time.monotonic()
    out = get(base, path, raw=raw, timeout=timeout)
    return out, time.monotonic() - t


def g24(base, w):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        models, cache = d / "models", d / "cache"
        models.mkdir()
        layout_a = write_big_gguf(models / "big_a.gguf")
        write_big_gguf(models / "big_b.gguf")
        proc, b1, log = start_server(PYTHON, models, cache, d / "server.log")
        need(proc is not None, "the server did not start on the big models")
        try:
            (_, ctype, body), t_page = timed(b1, "/view/big_a", raw=True)
            need("blk.23.ffn_down.weight" in body.decode("utf-8", "replace"), "/view/big_a does not list the model's tensors")
            _, t_stats = timed(b1, "/api/models/big_b/tensors")
            need(t_page < 1.5 and (t_stats < 1.5 or t_page <= 0.25 * t_stats),
                 f"/view/<id> took {t_page:.1f}s on a 1 GB model (its statistics take {t_stats:.1f}s): the page must answer "
                 "from the header and load statistics, renders and the terrain afterwards")
            st = get(b1, "/api/models/big_a/terrain/status")
            need(isinstance(st, dict) and st.get("state") in ("missing", "computing", "ready"),
                 f"/terrain/status before any request: {st!r}; expected state missing, computing or ready")
            box: dict = {}

            def fetch():
                try:
                    box["t"], box["secs"] = timed(b1, "/api/models/big_a/terrain")
                except Fail as e:
                    box["err"] = str(e)

            th = threading.Thread(target=fetch)
            th.start()
            samples = []
            while th.is_alive():
                samples.append(get(b1, "/api/models/big_a/terrain/status"))
                th.join(0.05)
            need("err" not in box, f"terrain of the 1 GB model: {box.get('err')}")
            final = get(b1, "/api/models/big_a/terrain/status")
            need(final.get("state") == "ready" and isinstance(final.get("total"), int) and final["total"] > 0
                 and final.get("done") == final["total"], f"/terrain/status after the terrain was served: {final!r}")
            for s in samples:
                need(isinstance(s.get("done"), int) and isinstance(s.get("total"), int) and 0 <= s["done"] <= s["total"],
                     f"/terrain/status sample {s!r}: need 0 <= done <= total")
            dones = [s["done"] for s in samples if s.get("state") == "computing"]
            need(dones == sorted(dones), f"/terrain/status went backwards: {dones}")
            if box["secs"] > 1.5:
                need(any(s.get("state") == "computing" and s["done"] < s["total"] for s in samples),
                     f"the terrain took {box['secs']:.1f}s but /terrain/status never reported it computing with done < total")
            cold_t, cold_secs = box["t"], box["secs"]
        finally:
            stop_server(proc, log)
        proc, b2, log = start_server(PYTHON, models, cache, d / "server.log")
        need(proc is not None, "the server did not restart on the same cache directory")
        try:
            warm_t, warm_secs = timed(b2, "/api/models/big_a/terrain")
            need(warm_t.get("heights") == cold_t.get("heights"), "after a restart the cached terrain differs from the computed one")
            need(warm_secs < 1.0 and (cold_secs < 1.0 or warm_secs <= 0.2 * cold_secs),
                 f"after a restart the terrain took {warm_secs:.2f}s (cold {cold_secs:.1f}s): cache it on disk in $MODEL_VIZ_CACHE")
        finally:
            stop_server(proc, log)
        name, off, size = layout_a[0]
        rng = random.Random(99)
        blocks = synth.enc_q8_0([rng.gauss(0, 0.05) for _ in range(32 * 4096)])
        with (models / "big_a.gguf").open("r+b") as f:
            f.seek(off)
            f.write(blocks[:size])
        later = time.time() + 2
        os.utime(models / "big_a.gguf", (later, later))
        proc, b3, log = start_server(PYTHON, models, cache, d / "server.log")
        need(proc is not None, "the server did not start after the model file changed")
        try:
            new_t = get(b3, "/api/models/big_a/terrain", timeout=600)
            need(new_t.get("heights") != cold_t.get("heights"),
                 f"big_a.gguf changed ({name} rewritten) but the server served the stale cached terrain")
        finally:
            stop_server(proc, log)


# ---------------------------------------------------------------- G25: terrain summary
def median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def expected_summary(heights: list[list[float]], layers: list[int], hidden: int) -> dict:
    """The terrain summary GOAL.md defines, from the heights alone."""
    bins, L = len(heights[0]), len(heights)
    m = [median(r) for r in heights]
    flat = [v for r in heights for v in r]
    dev = [v - m[i] for i, r in enumerate(heights) for v in r]
    mu = sum(dev) / len(dev)
    rough = math.sqrt(sum((x - mu) ** 2 for x in dev) / len(dev))
    if L == 1:
        trend = 0.0
    else:
        t = [i / (L - 1) for i in range(L)]
        tm, mm = sum(t) / L, sum(m) / L
        trend = sum((a - tm) * (b - mm) for a, b in zip(t, m)) / sum((a - tm) ** 2 for a in t)
    e = [median([heights[i][b] - m[i] for i in range(L)]) for b in range(bins)]
    ridges, b = [], 0
    while b < bins:
        if e[b] >= 0.15:
            first = b
            while b + 1 < bins and e[b + 1] >= 0.15:
                b += 1
            ridges.append({"bins": [first, b], "channels": [first * hidden // bins, (b + 1) * hidden // bins],
                           "height": max(e[first:b + 1])})
        b += 1
    ridges = sorted(ridges, key=lambda r: -r["height"])[:5]
    d = [m[i] - m[i - 1] for i in range(1, L)]
    steps = []
    if d:
        md = median([abs(x) for x in d])
        steps = [{"after_layer": layers[i - 1], "before_layer": layers[i], "jump": d[i - 1]}
                 for i in range(1, L) if abs(d[i - 1]) >= 0.1 and abs(d[i - 1]) >= 3 * md]
        steps = sorted(steps, key=lambda s: -abs(s["jump"]))[:3]
    return {"median": median(flat), "roughness": rough, "depth_trend": trend, "ridges": ridges, "steps": steps}


FEAT_LAYERS, FEAT_RIDGE, FEAT_STEP_FROM, FEAT_NORM_RIDGE = 6, (40, 43), 3, (10, 11)


def feature_weights() -> synth.Weights:
    """6 layers, hidden 64. Channels 40-43 are x6 in every layer's ffn_down only (a ridge made by
    one role), layers 3-5 are x4 (a step), and every layer's norm gain is 8 at channels 10-11
    (a norm ridge) and 1 elsewhere."""
    rng = random.Random(2468)
    out: synth.Weights = []
    for layer, role, shape in synth.layout(FEAT_LAYERS, 64):
        if role == "norm":
            out.append((layer, role, shape, [8.0 if c in FEAT_NORM_RIDGE else 1.0 for c in range(shape[0])]))
            continue
        rows, cols = shape
        vals = [rng.gauss(0, 0.02) for _ in range(rows * cols)]
        if role == "ffn_down":
            for i in range(FEAT_RIDGE[0], FEAT_RIDGE[1] + 1):
                for j in range(cols):
                    vals[i * cols + j] *= 6
        if role != "embed" and layer >= FEAT_STEP_FROM:
            vals = [v * 4 for v in vals]
        out.append((layer, role, shape, vals))
    return out


def close(a, b, tol: float = 1e-5) -> bool:
    return isinstance(a, (int, float)) and math.isfinite(a) and abs(a - b) <= tol


def check_summary(t: dict, mid: str) -> dict:
    s = t.get("summary")
    need(isinstance(s, dict), f"{mid}: the terrain has no summary object")
    exp = expected_summary(t["heights"], t["layers"], t["hidden"])
    for k in ("median", "roughness", "depth_trend"):
        need(close(s.get(k), exp[k]), f"{mid}: summary.{k} = {s.get(k)!r}, expected {exp[k]:.6g} from the heights")
    got_r = s.get("ridges")
    need(isinstance(got_r, list) and len(got_r) == len(exp["ridges"]),
         f"{mid}: summary.ridges {got_r!r}, expected {len(exp['ridges'])} ridge(s): {exp['ridges']}")
    for g, x in zip(got_r, exp["ridges"]):
        need(g.get("bins") == x["bins"] and g.get("channels") == x["channels"] and close(g.get("height"), x["height"]),
             f"{mid}: ridge {g!r}, expected {x}")
    got_s = s.get("steps")
    need(isinstance(got_s, list) and len(got_s) == len(exp["steps"]),
         f"{mid}: summary.steps {got_s!r}, expected {exp['steps']}")
    for g, x in zip(got_s, exp["steps"]):
        need(g.get("after_layer") == x["after_layer"] and g.get("before_layer") == x["before_layer"] and close(g.get("jump"), x["jump"]),
             f"{mid}: step {g!r}, expected {x}")
    return s


def g25(base, w):
    t = get(base, "/api/models/feat/terrain")
    need(isinstance(t, dict) and t.get("layers") == list(range(FEAT_LAYERS)) and t.get("hidden") == 64,
         f"feat: expected a terrain of {FEAT_LAYERS} layers x 64 channels")
    s = check_summary(t, "feat")
    need(len(s["ridges"]) >= 1 and s["ridges"][0]["channels"] == [FEAT_RIDGE[0], FEAT_RIDGE[1] + 1],
         f"feat: channels {FEAT_RIDGE[0]}-{FEAT_RIDGE[1]} are x6 in every layer's ffn_down, so the top ridge must be there; got {s['ridges']}")
    need(len(s["steps"]) >= 1 and s["steps"][0]["after_layer"] == FEAT_STEP_FROM - 1 and close(s["steps"][0]["jump"], math.log10(4), 0.05),
         f"feat: layers {FEAT_STEP_FROM}+ are x4, so the top step must be +{math.log10(4):.2f} after layer {FEAT_STEP_FROM - 1}; got {s['steps']}")
    a, a10 = get(base, "/api/models/fam_a/terrain"), get(base, "/api/models/fam_a10/terrain")
    sa, sa10 = check_summary(a, "fam_a"), check_summary(a10, "fam_a10")
    need(close(sa10["median"] - sa["median"], 1.0, 1e-3) and close(sa10["roughness"], sa["roughness"], 1e-3),
         "weights x10 must raise summary.median by exactly 1 and leave roughness unchanged")


# ---------------------------------------------------------------- G26: the viewer explains itself
def g26(base, w):
    guide = viewer_text(base, "/guide", with_scripts=True)
    low = guide.lower()
    for word in ("layer", "channel", "ridge", "rough", "rms", "quantiz"):
        need(word in low, f"/guide does not explain '{word}'")
    need("capabilit" in low or "accuracy" in low, "/guide does not say what the terrain does not measure (capability, accuracy)")
    need(low.count("<canvas") >= 3, "/guide must show at least three example terrains (smooth, a ridge, a step)")
    for path in ("/view", "/view/fam_a", "/compare?a=fam_a&b=fam_b"):
        need("/guide" in viewer_text(base, path), f"{path} does not link to /guide")
    page = viewer_text(base, "/view/fam_a", with_scripts=True).lower()
    need("summary" in page and "ridge" in page, "/view/fam_a does not show the terrain's findings (summary: ridges, steps, ...)")
    need("pointermove" in page or "mousemove" in page, "/view/fam_a has no hover readout on the terrain (pointermove)")
    need("?layer=" in page or "layer=" in page, "/view/fam_a: clicking the terrain must open that layer's tensors (/view/<id>?layer=<n>)")
    one = viewer_text(base, "/view/fam_a?layer=1")
    need("model.layers.1." in one and "model.layers.0." not in one, "/view/fam_a?layer=1 must show layer 1's tensors only")


# ---------------------------------------------------------------- G27-G30: what the features mean


def f32(vals: list[float]) -> list[float]:
    return list(struct.unpack(f"<{len(vals)}f", struct.pack(f"<{len(vals)}f", *vals)))


def channel_sums(ws: synth.Weights, hidden: int = 64) -> dict:
    """{(layer, role, name): [sum of squared weights per hidden channel]} over counted tensors,
    from the float32 values the fixture stored."""
    out = {}
    for layer, role, shape, vals in ws:
        if layer is None or len(shape) < 2 or hidden not in shape:
            continue
        rows, cols = shape
        axis = 0 if role in ("attn_o", "ffn_down") and rows == hidden else (1 if cols == hidden else 0)
        acc = [0.0] * hidden
        for k, v in enumerate(f32(vals)):
            i, j = divmod(k, cols)
            acc[i if axis == 0 else j] += v * v
        out[(layer, role, synth.hf_name(layer, role))] = acc
    return out


def g27(base, w):
    sums = channel_sums(feature_weights())
    t = get(base, "/api/models/feat/terrain")
    ridges = (t.get("summary") or {}).get("ridges") or []
    need(ridges and ridges[0].get("channels") == [FEAT_RIDGE[0], FEAT_RIDGE[1] + 1],
         f"feat: expected the top ridge at channels {FEAT_RIDGE[0]}-{FEAT_RIDGE[1]}; got {ridges}")
    r = ridges[0]
    lo, hi = r["channels"]
    by_role: dict[str, float] = {}
    by_layer: dict[int, float] = {}
    for (layer, role, _), acc in sums.items():
        x = sum(acc[lo:hi])
        by_role[role] = by_role.get(role, 0.0) + x
        by_layer[layer] = by_layer.get(layer, 0.0) + x
    tot = sum(by_role.values())
    roles = r.get("roles")
    need(isinstance(roles, dict) and set(roles) == set(by_role),
         f"feat ridge: roles {roles!r}, expected shares for {sorted(by_role)}")
    for role, x in by_role.items():
        need(close(roles[role], x / tot, 1e-4), f"feat ridge: roles[{role!r}] = {roles[role]!r}, expected {x / tot:.4f}")
    need(roles.get("ffn_down", 0) > 0.8, f"feat: the ridge is made by ffn_down alone, so its share must dominate; got {roles}")
    exp_layers = sorted(by_layer, key=lambda L: -by_layer[L])[:3]
    need(r.get("layers") == exp_layers, f"feat ridge: layers {r.get('layers')!r}, expected {exp_layers} (largest first)")
    layer, b = 4, 41
    cell = get(base, f"/api/models/feat/terrain/cell?layer={layer}&bin={b}")
    need(isinstance(cell, dict) and cell.get("layer") == layer and cell.get("bin") == b and cell.get("channels") == [41, 42],
         f"/terrain/cell?layer=4&bin=41: {cell!r}")
    need(close(cell.get("height"), t["heights"][t["layers"].index(layer)][b], 1e-9), "/terrain/cell height differs from the terrain's")
    mine = {name: acc[41] for (L, _, name), acc in sums.items() if L == layer}
    tot = sum(mine.values())
    got = cell.get("tensors")
    need(isinstance(got, list) and {g.get("name") for g in got} == set(mine),
         f"/terrain/cell: tensors {[g.get('name') for g in got or []]}, expected the {len(mine)} counted tensors of layer {layer}")
    need([g["share"] for g in got] == sorted((g["share"] for g in got), reverse=True), "/terrain/cell: tensors must be largest share first")
    for g in got:
        need(close(g.get("share"), mine[g["name"]] / tot, 1e-4), f"/terrain/cell: {g['name']} share {g.get('share')!r}, expected {mine[g['name']] / tot:.4f}")
    need(got[0]["name"] == synth.hf_name(layer, "ffn_down") and got[0].get("role") == "ffn_down",
         f"/terrain/cell: the top contributor at a ffn_down ridge must be {synth.hf_name(layer, 'ffn_down')}; got {got[0]}")
    for q in ("layer=99&bin=0", "layer=0&bin=64"):
        get(base, f"/api/models/feat/terrain/cell?{q}", ok=(404,))
    page = viewer_text(base, "/view/feat", with_scripts=True)
    need("/terrain/cell" in page, "/view/feat: hover must show the top contributor (from /terrain/cell)")


def expected_norms(ws: synth.Weights, hidden: int = 64) -> list:
    rows: dict[int, tuple[list[float], int]] = {}
    for layer, role, shape, vals in ws:
        if layer is None or role != "norm" or shape != (hidden,):
            continue
        s, n = rows.setdefault(layer, ([0.0] * hidden, 0))
        for c, v in enumerate(f32(vals)):
            s[c] += v * v
        rows[layer] = (s, n + 1)
    out = []
    for layer in sorted({L for L, *_ in ws if L is not None}):
        if layer not in rows:
            out.append(None)
            continue
        s, n = rows[layer]
        out.append([math.log10(max(math.sqrt(s[c] / n), 1e-12)) for c in range(hidden)])
    return out


def g28(base, w):
    for mid, ws in (("feat", feature_weights()), ("fam_a", FIX["fam_a"])):
        t = get(base, f"/api/models/{mid}/terrain")
        exp = expected_norms(ws)
        got = t.get("norms")
        need(isinstance(got, list) and len(got) == len(exp), f"{mid}: norms must have one entry per layer; got {type(got).__name__}")
        for i, (g, x) in enumerate(zip(got, exp)):
            need(isinstance(g, list) and len(g) == 64, f"{mid}: norms[{i}] must be 64 numbers")
            err = max(abs(a - b) for a, b in zip(g, x))
            need(err <= 1e-5, f"{mid}: norms[{i}] off by up to {err:.3g} decades from log10 RMS of the norm gains per bin")
    nr = (get(base, "/api/models/feat/terrain").get("summary") or {}).get("norm_ridges")
    want = [FEAT_NORM_RIDGE[0], FEAT_NORM_RIDGE[1] + 1]
    need(isinstance(nr, list) and len(nr) == 1 and nr[0].get("channels") == want and close(nr[0].get("height"), math.log10(8), 1e-5),
         f"feat: every norm gain is 8 at channels {want[0]}-{want[1] - 1}, so norm_ridges must be one ridge there of height log10(8); got {nr}")
    nr = (get(base, "/api/models/fam_a/terrain").get("summary") or {}).get("norm_ridges")
    need(nr == [], f"fam_a: its norm gains are 1 +- 2%, so norm_ridges must be []; got {nr}")


def g29(base, w):
    a, q = get(base, "/api/models/fam_a/terrain"), get(base, "/api/models/fam_a_q4/terrain")
    d = get(base, "/api/analysis/terrain-diff?a=fam_a&b=fam_a_q4")
    need(isinstance(d, dict) and d.get("a") == "fam_a" and d.get("b") == "fam_a_q4" and d.get("comparable") is True,
         f"terrain-diff fam_a vs its Q4_0 copy: {str(d)[:200]}")
    exp = [[y - x for x, y in zip(ra, rb)] for ra, rb in zip(a["heights"], q["heights"])]
    got = d.get("diff")
    need(isinstance(got, list) and len(got) == len(exp) and all(isinstance(r, list) and len(r) == len(e) for r, e in zip(got, exp)),
         "terrain-diff: diff must have the terrains' shape")
    err = max(abs(x - y) for rg, re_ in zip(got, exp) for x, y in zip(rg, re_))
    need(err <= 1e-9, f"terrain-diff: diff is off by {err:.3g} from b - a")
    flat = [abs(v) for r in exp for v in r]
    need(close(d.get("mean_abs"), sum(flat) / len(flat), 1e-9) and close(d.get("max_abs"), max(flat), 1e-9),
         f"terrain-diff: mean_abs {d.get('mean_abs')!r} / max_abs {d.get('max_abs')!r}")
    top = d.get("top")
    cells = sorted(((abs(v), i, b) for i, r in enumerate(exp) for b, v in enumerate(r)), reverse=True)[:5]
    need(isinstance(top, list) and len(top) == 5, f"terrain-diff: top must list 5 cells; got {top!r}")
    for g, (_, i, b) in zip(top, cells):
        need(close(abs(g.get("diff", 0)), abs(exp[i][b]), 1e-9) and g.get("channels") == [b, b + 1],
             f"terrain-diff: top cell {g}, expected layer {a['layers'][i]} bin {b} diff {exp[i][b]:.4g}")
    other = get(base, "/api/analysis/terrain-diff?a=fam_a&b=feat")
    need(other.get("comparable") is False and isinstance(other.get("reason"), str) and "diff" not in other,
         f"fam_a and feat have different layers, so they are not comparable; got {str(other)[:200]}")
    get(base, "/api/analysis/terrain-diff?a=fam_a&b=nosuchmodel", ok=(404,))
    page = viewer_text(base, "/compare?a=fam_a&b=fam_a_q4", with_scripts=True)
    need("terrain-diff" in page, "/compare does not show where the two terrains differ (/api/analysis/terrain-diff)")


GUIDE_ANCHORS = ("ridges", "norms", "roughness", "depth", "steps", "level", "similar", "quantization", "spectral")
CONFIDENCE = ("well established", "plausible", "not known")


def reference_sources() -> set[str]:
    text = (Path(__file__).resolve().parent / "reference" / "interpretation.md").read_text()
    return set(re.findall(r"https://(?:arxiv\.org/abs/\d{4}\.\d{4,5}|doi\.org/[^\s)]+)", text))


def g30(base, w):
    guide = viewer_text(base, "/guide")
    low = guide.lower()
    for a in GUIDE_ANCHORS:
        need(re.search(rf"""id=["']{a}["']""", guide) is not None, f"/guide has no section #{a}")
    for c in CONFIDENCE:
        need(c in low, f"/guide never uses the confidence label '{c}'")
    need("activation" in low and "consistent with" in low,
         "/guide must say that the terrain measures weights while most research measures activations ('consistent with', not 'is')")
    cited = {u for u in reference_sources() if u in guide}
    need(len(cited) >= 8, f"/guide links {len(cited)} of the sources in goal/reference/interpretation.md; link each section's sources (at least 8)")
    page = viewer_text(base, "/view/feat", with_scripts=True)
    for a in ("ridges", "steps", "norms"):
        need(f"/guide#{a}" in page, f"/view/feat: the {a} finding must link to /guide#{a}")
    need(any(c in page.lower() for c in CONFIDENCE), "/view/feat: findings carry no confidence label")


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
    ("G19", "whole-model terrain: log10 RMS per (layer, channel bin)", g19),
    ("G20", "terrain is stable under quantization, separates models, keeps magnitude and outlier ridges", g20),
    ("G21", "viewer shows the terrain in 3D, alone and side by side", g21), ("G22", "correlation controls for model size", g22),
    ("G23", "shape distance vs benchmark distance (Mantel)", g23),
    ("G24", "big model: header-only page, terrain progress, disk cache across restarts", g24),
    ("G25", "terrain summary: level, roughness, depth trend, ridges, steps", g25),
    ("G26", "viewer explains itself: guide, findings, hover, page per layer", g26),
    ("G27", "ridges and cells broken down by role, layer and tensor", g27),
    ("G28", "terrain carries per-channel norm gains and their ridges", g28),
    ("G29", "two terrains on one grid differenced cell by cell", g29),
    ("G30", "guide and findings say what features mean, with confidence and sources", g30),
    ("G31", "NVFP4 safetensors (compressed-tensors and ModelOpt) are dequantized", g31),
    ("G32", "MXFP8 safetensors are dequantized", g32),
    ("G33", "an undecodable tensor is an error on that tensor, not on the model", g33),
    ("G34", "sharded checkpoints with shards in subdirectories or missing shards are one model", g34),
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
    global PYTHON
    PYTHON = args.python
    results: list[tuple[str, str, str]] = []
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        weights = make_models(d)
        with tempfile.TemporaryDirectory() as cache:
            proc, base, log = start_server(args.python, d, Path(cache), d / "server.log")
            try:
                for oid, desc, fn in OUTCOMES:
                    if proc is None:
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
                if proc is not None:
                    stop_server(proc, log)
    for oid, desc, err in results:
        print(f"{'FAIL' if err else 'PASS'} {oid} {desc}" + (f": {err}" if err else ""))
    passed = sum(1 for *_, e in results if not e)
    print(f"GOAL: {passed}/{len(results)}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
