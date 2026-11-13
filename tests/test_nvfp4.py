"""NVFP4 (compressed-tensors and ModelOpt layouts) on synthetic safetensors files."""

import json
import math
import struct
import threading
import tracemalloc
import urllib.error
import urllib.request

import numpy as np
import pytest

from model_viz import readers
from model_viz.readers import (
    read_kurtosis,
    read_safetensors,
    read_tensor,
    read_values,
    safetensors_tensor_count,
    tensor_headers,
    tensor_names,
)
from model_viz.server import make_server

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def dec_e4m3(code):
    sign = -1.0 if code & 0x80 else 1.0
    e, m = (code >> 3) & 0xF, code & 0x7
    if e == 0xF and m == 0x7:
        return math.nan
    if e == 0:
        return sign * m * 2.0**-9
    return sign * (1 + m / 8) * 2.0 ** (e - 7)


def ref(packed, scales, rows, cols, factor):
    """Copy of goal/synth.py nvfp4_values."""
    q = []
    for byte in packed[: rows * cols // 2]:
        for nib in (byte & 0x0F, byte >> 4):
            q.append((-1.0 if nib & 0x8 else 1.0) * E2M1[nib & 0x7])
    g = cols // 16
    return [q[r * cols + c] * dec_e4m3(scales[r * g + c // 16]) * factor
            for r in range(rows) for c in range(cols)]


def write(path, entries):
    header, blobs, off = {}, [], 0
    for name, dtype, shape, raw in entries:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def f32(x):
    return np.asarray(x, dtype="<f4").tobytes()


ROWS, COLS = 3, 32
SCALE_CODES = [0x38, 0x30, 0x40, 0x3C, 0x28, 0x44]  # 1, .5, 2, 1.5, .125, 3 (E4M3)


def data():
    rng = np.random.default_rng(1)
    packed = rng.integers(0, 256, ROWS * COLS // 2, dtype=np.uint8)
    packed[0:4] = [0x80, 0xF7, 0x21, 0x00]  # -0, 6 / -6 ... zero, negative, order
    return bytes(packed), bytes(SCALE_CODES)


def ct_file(path, extra=(), g=4.0, drop=()):
    p, s = data()
    ents = [("ln.weight", "F32", (2,), f32([1, 2])),
            ("m.weight_packed", "U8", (ROWS, COLS // 2), p),
            ("m.weight_scale", "F8_E4M3", (ROWS, COLS // 16), s),
            ("m.weight_global_scale", "F32", (1,), f32([g])),
            ("m.input_global_scale", "F32", (1,), f32([2.0])),
            *extra]
    write(path, [e for e in ents if e[0] not in drop])


def mo_file(path, g=4.0, drop=()):
    p, s = data()
    ents = [("m.weight", "U8", (ROWS, COLS // 2), p),
            ("m.weight_scale", "F8_E4M3", (ROWS, COLS // 16), s),
            ("m.weight_scale_2", "F32", (), f32(g)),
            ("m.input_scale", "F32", (), f32(0.5)),
            ("m.k_scale", "F32", (), f32(0.25)),
            ("ln.weight", "F32", (2,), f32([1, 2]))]
    write(path, [e for e in ents if e[0] not in drop])


def both(tmp_path):
    a, b = tmp_path / "ct.safetensors", tmp_path / "mo.safetensors"
    ct_file(a)
    mo_file(b)
    return a, b


def expect(factor):
    p, s = data()
    return np.array(ref(p, s, ROWS, COLS, factor))


def flat(v):
    return np.asarray(v, dtype=np.float64)


def test_values_both_layouts_and_conventions(tmp_path):
    a, b = both(tmp_path)
    _, ct = read_tensor(a, "m.weight")
    shape, mo = read_tensor(b, "m.weight")
    assert shape == (ROWS, COLS)
    np.testing.assert_allclose(flat(ct), expect(0.25), rtol=1e-6)
    np.testing.assert_allclose(flat(mo), expect(4.0), rtol=1e-6)
    assert not np.allclose(flat(ct), flat(mo))
    e = expect(4.0)
    assert (e < 0).any() and (e == 0).any()


def test_nibble_order(tmp_path):
    f = tmp_path / "n.safetensors"
    packed = bytearray(16)
    packed[0], packed[1] = 0x21, 0x43
    write(f, [("m.weight", "U8", (1, 16), bytes(packed)),
              ("m.weight_scale", "F8_E4M3", (1, 2), bytes([0x38, 0x38])),
              ("m.weight_scale_2", "F32", (), f32(1.0))])
    _, v = read_tensor(f, "m.weight")
    assert list(flat(v)[:4]) == [0.5, 1.0, 1.5, 2.0]  # low nibble = even column


def test_listing_and_counts(tmp_path):
    a, b = both(tmp_path)
    h = tensor_headers(a)
    assert [x[0] for x in h] == ["ln.weight", "m.weight", "m.input_global_scale"]
    assert h[1] == ("m.weight", "NVFP4", (ROWS, COLS))
    hb = tensor_headers(b)
    assert [x[0] for x in hb] == ["m.weight", "m.input_scale", "m.k_scale", "ln.weight"]
    assert hb[0][1:] == ("NVFP4", (ROWS, COLS))
    for f, hh in ((a, h), (b, hb)):
        assert tensor_names(f) == [x[0] for x in hh]
        assert safetensors_tensor_count(f) == len(hh)
        assert [s["name"] for s in read_safetensors(f)] == [x[0] for x in hh]
        assert [n for n, _, _ in read_values(f)] == [x[0] for x in hh]


def test_stats_kurtosis_span_take(tmp_path):
    a, b = both(tmp_path)
    for f, fac in ((a, 0.25), (b, 4.0)):
        e = expect(fac)
        st = next(s for s in read_safetensors(f) if s["name"] == "m.weight")
        assert st["dtype"] == "NVFP4" and st["shape"] == [ROWS, COLS]
        assert st["mean"] == pytest.approx(e.mean(), rel=1e-6, abs=1e-9)
        assert st["std"] == pytest.approx(e.std(), rel=1e-6)
        assert st["zero_fraction"] == pytest.approx((e == 0).mean())
        ks = [k for sh, k in read_kurtosis(f) if sh == (ROWS, COLS)][0]
        d = e - e.mean()
        assert ks == pytest.approx((d**4).mean() / (d**2).mean() ** 2, rel=1e-6)
        _, v = read_tensor(f, "m.weight")
        np.testing.assert_allclose(v.read_span(20, 70), e[20:70], rtol=1e-6)
        idx = np.array([0, 5, 31, 32, 95, 40])
        np.testing.assert_allclose(v.take(idx), e[idx], rtol=1e-6)
        assert readers.count_nonfinite(v) == 0


def test_server_endpoints(tmp_path):
    d = tmp_path / "models"
    d.mkdir()
    ct_file(d / "ct.safetensors")
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        def get(path):
            with urllib.request.urlopen(base + path) as r:
                return r.status, r.read()

        st, body = get("/api/models/ct/tensors")
        assert st == 200
        rows = json.loads(body)
        names = [r["name"] for r in (rows["tensors"] if isinstance(rows, dict) else rows)]
        assert names == ["ln.weight", "m.weight", "m.input_global_scale"]
        st, body = get("/api/models/ct/shape")
        assert st == 200 and b"weight_scale" not in body and b"weight_packed" not in body
        st, body = get("/api/models/ct/shape?tensor=m.weight")
        assert st == 200
        for suffix in ("fingerprint", "terrain"):
            try:
                st, body = get(f"/api/models/ct/{suffix}")
                assert b"weight_global_scale" not in body
            except urllib.error.HTTPError as e:
                assert e.code in (404, 422)  # tiny model: nothing terrain-shaped
        st, body = get("/api/models/ct/render.png?tensor=m.weight")
        assert st == 200 and body[:4] == b"\x89PNG"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def index(d, wm):
    (d / "m.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))


@pytest.mark.parametrize("layout", ["ct", "mo"])
def test_sharded(tmp_path, layout):
    p, s = data()
    if layout == "ct":
        s1 = [("m.weight_packed", "U8", (ROWS, COLS // 2), p)]
        s2 = [("m.weight_scale", "F8_E4M3", (ROWS, COLS // 16), s),
              ("m.weight_global_scale", "F32", (1,), f32([4.0]))]
        fac = 0.25
    else:
        s1 = [("m.weight", "U8", (ROWS, COLS // 2), p)]
        s2 = [("m.weight_scale", "F8_E4M3", (ROWS, COLS // 16), s),
              ("m.weight_scale_2", "F32", (), f32(4.0))]
        fac = 4.0
    write(tmp_path / "a.safetensors", s1)
    write(tmp_path / "b.safetensors", s2)
    wm = {e[0]: "a.safetensors" for e in s1} | {e[0]: "b.safetensors" for e in s2}
    index(tmp_path, wm)
    idx = tmp_path / "m.safetensors.index.json"
    assert tensor_headers(idx) == [("m.weight", "NVFP4", (ROWS, COLS))]
    assert safetensors_tensor_count(idx) == 1
    shape, v = read_tensor(idx, "m.weight")
    assert shape == (ROWS, COLS)
    np.testing.assert_allclose(flat(v), expect(fac), rtol=1e-6)
    assert [x["name"] for x in read_safetensors(idx)] == ["m.weight"]
    assert read_tensor(idx, "nope") is None


@pytest.mark.parametrize("kind", ["ct", "mo"])
def test_missing_scale_is_per_tensor_error(tmp_path, kind):
    f = tmp_path / "x.safetensors"
    if kind == "ct":
        ct_file(f, drop={"m.weight_global_scale"})
        bad = "m.weight_packed"
    else:
        mo_file(f, drop={"m.weight_scale_2"})
        bad = "m.weight"
    names = tensor_names(f)
    assert bad in names and "ln.weight" in names
    rows = {r["name"]: r for r in read_safetensors(f)}
    assert "error" in rows[bad] and "error" not in rows["ln.weight"]
    with pytest.raises(ValueError, match="unsupported dtype"):
        read_tensor(f, bad)


def test_bad_scale_shape_not_grouped(tmp_path):
    f = tmp_path / "x.safetensors"
    p, _ = data()
    write(f, [("m.weight", "U8", (ROWS, COLS // 2), p),
              ("m.weight_scale", "F8_E4M3", (ROWS, 3), bytes(ROWS * 3)),
              ("m.weight_scale_2", "F32", (), f32(1.0))])
    rows = list(read_safetensors(f))
    assert any("error" in r for r in rows)


def test_plain_u8_still_unsupported(tmp_path):
    f = tmp_path / "x.safetensors"
    write(f, [("w", "U8", (4,), b"abcd")])
    rows = list(read_safetensors(f))
    assert any("error" in r for r in rows)


def test_big_tensor_streams(tmp_path):
    rows, cols = 4096, 16384
    rng = np.random.default_rng(0)
    packed = rng.integers(0, 256, rows * cols // 2, dtype=np.uint8).tobytes()
    scales = rng.integers(0x20, 0x50, rows * cols // 16, dtype=np.uint8).tobytes()
    f = tmp_path / "big.safetensors"
    write(f, [("m.weight", "U8", (rows, cols // 2), packed),
              ("m.weight_scale", "F8_E4M3", (rows, cols // 16), scales),
              ("m.weight_scale_2", "F32", (), f32(2.0))])
    del packed, scales
    tracemalloc.start()
    try:
        st = next(read_safetensors(f))
        k = next(read_kurtosis(f))
        _, v = read_tensor(f, "m.weight")
        span = v.read_span(cols * 5 + 3, cols * 5 + 100)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert st["shape"] == [rows, cols] and math.isfinite(k[1])
    assert len(span) == 97
    assert peak < 48 * 1024 * 1024
