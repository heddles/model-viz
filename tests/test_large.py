"""Large-tensor bounds, chunked-stats accuracy, and golden regression tests."""

import hashlib
import json
import math
import struct
import threading
import time
import tracemalloc
import urllib.request

import numpy as np
import pytest

from model_viz import readers
from model_viz.readers import (
    STATS_CHUNK,
    Bf16Values,
    read_safetensors,
    read_tensor,
    read_values,
)
from model_viz.render import render_png
from model_viz.server import make_server
from model_viz.shape import MAX_POINTS, tensor_points

_DT = {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}


def write_raw(path, tensors):
    """tensors: [(name, dtype, shape, ndarray of storage dtype)]"""
    hdr, off = {}, 0
    for n, d, sh, a in tensors:
        nb = a.size * a.itemsize
        hdr[n] = {"dtype": d, "shape": list(sh), "data_offsets": [off, off + nb]}
        off += nb
    h = json.dumps(hdr).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for _, _, _, a in tensors:
            f.write(a.tobytes())


def write_big(path, rows=4096, cols=4096):
    hdr = {"w": {"dtype": "F32", "shape": [rows, cols], "data_offsets": [0, rows * cols * 4]}}
    h = json.dumps(hdr).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        base = (np.arange(cols, dtype="<f4") % 1000) - 500
        for r in range(0, rows, 256):
            f.write((base[None, :] + (r % 7)).repeat(256, axis=0).astype("<f4").tobytes())


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    d = tmp_path_factory.mktemp("big")
    write_big(d / "big.safetensors")
    return d


def test_large_tensor_endpoints(big):
    srv = make_server(big, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/api/models/big"
    try:
        for suffix in ("/tensors", "/shape", "/fingerprint", "/render.png?tensor=w"):
            t0 = time.monotonic()
            with urllib.request.urlopen(base + suffix) as r:
                body = r.read()
                assert r.status == 200
            assert time.monotonic() - t0 < 10
            if suffix == "/tensors":
                assert json.loads(body)[0]["shape"] == [4096, 4096]
            elif suffix == "/shape":
                assert len(json.loads(body)["tensors"][0]["points"]) <= MAX_POINTS
            elif suffix == "/fingerprint":
                fp = json.loads(body)
                prof = fp["tensors"][0]["profile"]
                assert len(prof) == 32 and all(math.isfinite(x) for x in prof)
            else:
                assert body.startswith(b"\x89PNG")
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def test_memory_bounded(big):
    p = big / "big.safetensors"
    tracemalloc.start()
    try:
        list(read_safetensors(p))
        shape, vals = read_tensor(p, "w")
        pts = tensor_points(shape, vals)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 32 * 1024**2  # tensor is 64 MiB
    assert len(pts) <= MAX_POINTS


def test_fingerprint_memory_bounded(big):
    from model_viz.fingerprint import model_fingerprint

    p = big / "big.safetensors"
    assert p.stat().st_size >= 64 * 1024**2
    tracemalloc.start()
    try:
        fp = model_fingerprint(p)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 32 * 1024**2  # tensor is 64 MiB
    assert [t["name"] for t in fp["tensors"]] == ["w"]
    assert fp["vector"] and all(math.isfinite(v) for v in fp["vector"])


def test_points_deterministic_and_capped(big):
    shape, vals = read_tensor(big / "big.safetensors", "w")
    a = tensor_points(shape, vals)
    b = tensor_points(shape, np.array(vals))
    assert len(a) <= MAX_POINTS and a == b


def test_points_gather_only_sampled():
    class Spy:
        size = 1_000_000
        calls = []

        def take(self, idx):
            self.calls.append(len(idx))
            return np.ones(len(idx), dtype=np.float32)

    s = Spy()
    assert len(tensor_points((1000, 1000), s)) <= MAX_POINTS
    from model_viz.shape import _grid_indices
    ri, ci = _grid_indices(1000, 1000)
    assert s.calls == [len(ri) * len(ci)]


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
def test_chunked_stats_match_reference(tmp_path, dtype):
    rng = np.random.default_rng(1)
    n = 3 * STATS_CHUNK + 17
    f = (rng.standard_normal(n) * 3 + 1).astype("<f4")
    f[::11] = 0
    if dtype == "F32":
        st, ref = f, f.astype(np.float64)
    elif dtype == "F16":
        st = f.astype("<f2")
        ref = st.astype(np.float64)
    else:
        st = (f.view("<u4") >> 16).astype("<u2")
        ref = (st.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    p = tmp_path / "m.safetensors"
    write_raw(p, [("t", dtype, (n,), st)])
    (s,) = list(read_safetensors(p))
    # chunked sums differ from one-shot numpy in the last digits: compare with tolerance
    assert s["mean"] == pytest.approx(ref.mean(), rel=1e-9)
    assert s["std"] == pytest.approx(ref.std(), rel=1e-9)
    assert s["l2_norm"] == pytest.approx(np.sqrt((ref * ref).sum()), rel=1e-9)
    assert s["zero_fraction"] == pytest.approx((ref == 0).mean(), rel=1e-12)


def _golden_file(tmp_path):
    rng = np.random.default_rng(7)
    f32 = rng.standard_normal(1000).astype("<f4")
    f32[::7] = 0
    f16 = rng.standard_normal(500).astype("<f2")
    bf = (rng.standard_normal(300).astype("<f4").view("<u4") >> 16).astype("<u2")
    p = tmp_path / "g.safetensors"
    write_raw(p, [("a", "F32", (1000,), f32), ("b", "F16", (500,), f16), ("c", "BF16", (300,), bf)])
    return p


GOLD_STATS = [
    {"name": "a", "dtype": "F32", "shape": [1000], "mean": -0.06526763338292949, "std": 0.8683543461124403, "l2_norm": 27.53723178498108, "zero_fraction": 0.143, "nonfinite_count": 0},
    {"name": "b", "dtype": "F16", "shape": [500], "mean": -0.0227459192276001, "std": 1.0540539993884073, "l2_norm": 23.574851117962606, "zero_fraction": 0.0, "nonfinite_count": 0},
    {"name": "c", "dtype": "BF16", "shape": [300], "mean": -0.04693351745605469, "std": 1.015520687222412, "l2_norm": 17.60810910834106, "zero_fraction": 0.0, "nonfinite_count": 0},
]
GOLD_HASHES = {
    "a": ("17b24eeac38a3bcda222243efea34c9094df19ba8efc44a2ce3ef4539ccab2c7", "21339b452620e454b7dec7b1b0e8fc1afec89b2bb7ae83cb33d5cd1e56757b04"),
    "b": ("b5fff52070c50edd826cb954944d488c41e34cb3bc463142170c0770abefba31", "b9c9b003e21886faabf2659fdd9350226924fb7f271910c970defa68356cd0bc"),
    "c": ("e1d7ae8cae78258d41e82d3e42ca7649c615ba79e0a37c4c62517c6a6f82ad7b", "b462a7e5c058364fa3dab94b9a03ee352e06d066e8171b1b8cf3a98d4a25650a"),
}


def test_small_tensor_golden(tmp_path):
    """Golden values regenerated for the 2-D grid sampler (1-D tensors are strips)."""
    p = _golden_file(tmp_path)
    assert list(read_safetensors(p)) == GOLD_STATS
    for name, shape, vals in read_values(p):
        pts = tensor_points(shape, vals)
        assert hashlib.sha256(json.dumps(pts).encode()).hexdigest() == GOLD_HASHES[name][0]
        assert hashlib.sha256(render_png(pts)).hexdigest() == GOLD_HASHES[name][1]
    assert isinstance(read_tensor(p, "c")[1], Bf16Values)


def test_read_tensor_only_requested(tmp_path, monkeypatch):
    p = _golden_file(tmp_path)
    calls = []
    real = np.memmap

    def spy(*a, **k):
        calls.append(k.get("shape"))
        return real(*a, **k)

    monkeypatch.setattr(readers.np, "memmap", spy)
    shape, vals = read_tensor(p, "b")
    assert shape == (500,) and calls == [(500,)]
    calls.clear()
    assert read_tensor(p, "nope") is None and calls == []


def test_tensors_second_request_faster(big):
    srv = make_server(big, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/api/models/big/tensors"
    try:
        t0 = time.monotonic()
        b1 = urllib.request.urlopen(url).read()
        t1 = time.monotonic() - t0
        t0 = time.monotonic()
        b2 = urllib.request.urlopen(url).read()
        t2 = time.monotonic() - t0
    finally:
        srv.shutdown()
        srv.server_close()
    assert b1 == b2
    assert t1 > 5 * t2
