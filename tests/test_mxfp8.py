"""MXFP8 (F8_E4M3 weight + U8 E8M0 per-32 scale) on synthetic safetensors files."""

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
from model_viz.fingerprint import model_fingerprint
from model_viz.readers import (
    read_kurtosis, read_safetensors, read_tensor, read_values,
    safetensors_tensor_count, tensor_headers, tensor_names,
)
from model_viz.server import make_server

ROWS, COLS = 4, 64


def dec_e4m3(code):
    sign = -1.0 if code & 0x80 else 1.0
    e, m = (code >> 3) & 0xF, code & 0x7
    if e == 0xF and m == 0x7:
        return math.nan
    if e == 0:
        return sign * m * 2.0**-9
    return sign * (1 + m / 8) * 2.0 ** (e - 7)


def ref(codes, scales, rows, cols):
    """Copy of goal/synth.py mxfp8_values."""
    g = cols // 32
    return [dec_e4m3(codes[r * cols + c]) * 2.0 ** (scales[r * g + c // 32] - 127)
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


def data(scales=(120, 127, 130, 140, 100, 127, 135, 118)):
    rng = np.random.default_rng(3)
    codes = rng.integers(0, 256, ROWS * COLS, dtype=np.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0x38
    codes[0:3] = [0x00, 0x80, 0xB8]
    return bytes(codes), bytes(scales)


def mx_file(path, scales=(120, 127, 130, 140, 100, 127, 135, 118)):
    c, s = data(scales)
    write(path, [("ln.weight", "F32", (2,), f32([1, 2])),
                 ("m.weight", "F8_E4M3", (ROWS, COLS), c),
                 ("m.weight_scale", "U8", (ROWS, COLS // 32), s)])
    return np.array(ref(c, s, ROWS, COLS))


def flat(v):
    return np.asarray(v, dtype=np.float64)


def test_listing_and_counts(tmp_path):
    f = tmp_path / "a.safetensors"
    mx_file(f)
    h = tensor_headers(f)
    assert h == [("ln.weight", "F32", (2,)), ("m.weight", "MXFP8", (ROWS, COLS))]
    assert tensor_names(f) == ["ln.weight", "m.weight"]
    assert safetensors_tensor_count(f) == 2
    assert [s["name"] for s in read_safetensors(f)] == ["ln.weight", "m.weight"]
    assert [n for n, _, _ in read_values(f)] == ["ln.weight", "m.weight"]


def test_values_scales_below_and_above_127(tmp_path):
    f = tmp_path / "a.safetensors"
    e = mx_file(f)
    st = next(s for s in read_safetensors(f) if s["name"] == "m.weight")
    assert st["dtype"] == "MXFP8" and st["shape"] == [ROWS, COLS]
    assert st["mean"] == pytest.approx(e.mean(), rel=1e-6, abs=1e-12)
    assert st["std"] == pytest.approx(e.std(), rel=1e-6)
    assert st["zero_fraction"] == pytest.approx((e == 0).mean())
    ks = [k for sh, k in read_kurtosis(f) if sh == (ROWS, COLS)][0]
    d = e - e.mean()
    assert ks == pytest.approx((d**4).mean() / (d**2).mean() ** 2, rel=1e-6)
    shape, v = read_tensor(f, "m.weight")
    assert shape == (ROWS, COLS) and isinstance(v, readers.Mxfp8Values)
    np.testing.assert_allclose(flat(v), e, rtol=1e-6)
    np.testing.assert_allclose(v.read_span(20, 150), e[20:150], rtol=1e-6)
    idx = np.array([0, 5, 31, 32, 95, 40, 255])
    np.testing.assert_allclose(v.take(idx), e[idx], rtol=1e-6)
    assert readers.count_nonfinite(v) == 0


def test_scale_255_is_nan(tmp_path):
    f = tmp_path / "a.safetensors"
    mx_file(f, scales=(120, 255, 130, 140, 100, 127, 135, 118))
    _, v = read_tensor(f, "m.weight")
    assert readers.count_nonfinite(v) == 32
    a = flat(v)
    assert np.isnan(a[32:64]).all() and np.isfinite(a[:32]).all()
    st = next(s for s in read_safetensors(f) if s["name"] == "m.weight")
    assert 32 in [x for x in st.values() if isinstance(x, int)]


def test_plain_fp8_without_scale(tmp_path):
    c, _ = data()
    exp = np.array([dec_e4m3(x) for x in c])
    for extra in ([], [("m.weight_scale", "U8", (ROWS, 3), bytes(ROWS * 3))]):
        f = tmp_path / f"p{len(extra)}.safetensors"
        write(f, [("m.weight", "F8_E4M3", (ROWS, COLS), c), *extra])
        if not extra:
            assert tensor_headers(f) == [("m.weight", "F8_E4M3", (ROWS, COLS))]
            _, v = read_tensor(f, "m.weight")
            np.testing.assert_allclose(flat(v), exp)
        else:
            assert tensor_headers(f) == [("m.weight", "F8_E4M3", (ROWS, COLS))]
            recs = list(read_safetensors(f))
            assert len(recs) == 1 and "scale shape mismatch" in recs[0]["error"]


def test_only_filter_fetches_scale(tmp_path):
    f = tmp_path / "a.safetensors"
    e = mx_file(f)
    _, v = read_tensor(f, "m.weight")
    np.testing.assert_allclose(flat(v), e, rtol=1e-6)


def test_terrain_and_fingerprint_match_dequantized(tmp_path):
    rng = np.random.default_rng(7)
    cols, hid = 32, 32
    mx, fl = [], []
    for i in range(2):
        for nm in ("self_attn.q_proj", "self_attn.k_proj", "mlp.gate_proj", "mlp.down_proj"):
            n = f"model.layers.{i}.{nm}.weight"
            c = rng.integers(0, 0x78, 32 * cols, dtype=np.uint8)
            s = rng.integers(115, 130, 32, dtype=np.uint8)
            mx += [(n, "F8_E4M3", (32, cols), bytes(c)), (n[:-6] + "weight_scale", "U8", (32, 1), bytes(s))]
            fl.append((n, "F32", (32, cols), f32(ref(bytes(c), bytes(s), 32, cols))))
    d1, d2 = tmp_path / "mx", tmp_path / "fl"
    d1.mkdir(), d2.mkdir()
    write(d1 / "m.safetensors", mx)
    write(d2 / "m.safetensors", fl)
    a, b = model_fingerprint(d1 / "m.safetensors"), model_fingerprint(d2 / "m.safetensors")
    assert [t["name"] for t in a["tensors"]] == [t["name"] for t in b["tensors"]]
    assert len(a["tensors"]) == 8
    np.testing.assert_allclose(a["vector"], b["vector"], rtol=1e-4, atol=1e-6)
    out = []
    for d in (d1, d2):
        srv = make_server(d, 0)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/api/models/m/terrain"
            try:
                with urllib.request.urlopen(url) as r:
                    out.append((r.status, json.loads(r.read())))
            except urllib.error.HTTPError as e:
                out.append((e.code, None))
        finally:
            srv.shutdown(); srv.server_close(); t.join(5)
    assert out[0][0] == out[1][0]
    if out[0][1] is not None:
        assert out[0][1].keys() == out[1][1].keys()


def test_server_tensors_200(tmp_path):
    d = tmp_path / "models"
    d.mkdir()
    mx_file(d / "mx.safetensors")
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/api/models/mx/tensors") as r:
            assert r.status == 200
            body = r.read()
        assert b"MXFP8" in body and b"weight_scale" not in body
    finally:
        srv.shutdown(); srv.server_close(); t.join(5)


def test_big_tensor_streams(tmp_path):
    rows, cols = 4096, 16384
    rng = np.random.default_rng(0)
    c = rng.integers(0, 0x78, rows * cols, dtype=np.uint8).tobytes()
    s = rng.integers(110, 130, rows * cols // 32, dtype=np.uint8).tobytes()
    f = tmp_path / "big.safetensors"
    write(f, [("m.weight", "F8_E4M3", (rows, cols), c), ("m.weight_scale", "U8", (rows, cols // 32), s)])
    del c, s
    tracemalloc.start()
    try:
        st = next(read_safetensors(f))
        _, v = read_tensor(f, "m.weight")
        span = v.read_span(cols * 5 + 3, cols * 5 + 100)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert st["dtype"] == "MXFP8" and len(span) == 97
    assert peak < 48 * 1024 * 1024


def _mismatch_file(path, cols=64, sc_shape=(8, 3)):
    codes = bytes([0x38]) * (8 * cols)
    sc = bytes([127]) * math.prod(sc_shape)
    write(path, [("m.weight", "F8_E4M3", (8, cols), codes), ("m.weight_scale", "U8", sc_shape, sc)])


@pytest.mark.parametrize("cols,sc_shape,exp", [(64, (8, 3), "[8, 2]"), (48, (8, 1), "cols % 32")])
def test_scale_shape_mismatch_reports_weight_error(tmp_path, cols, sc_shape, exp):
    p = tmp_path / "x.safetensors"
    _mismatch_file(p, cols, sc_shape)
    ents = list(read_safetensors(p))
    assert len(ents) == 1 and ents[0]["name"] == "m.weight"
    e = ents[0]
    assert "scale shape mismatch" in e["error"] and str(list(sc_shape)) in e["error"] and exp in e["error"]
    assert set(e) == {"name", "dtype", "shape", "error"}
    assert "U8" not in e["error"]
    assert [h[0] for h in tensor_headers(p)] == ["m.weight"]
    with pytest.raises(readers.UnsupportedDtype, match="scale shape mismatch"):
        read_tensor(p, "m.weight")


def test_scale_shape_mismatch_server_200(tmp_path):
    d = tmp_path / "models"
    d.mkdir()
    _mismatch_file(d / "mm.safetensors")
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/api/models/mm/tensors") as r:
            assert r.status == 200
            body = r.read()
        assert b"scale shape mismatch" in body and b"weight_scale\"" not in body and b"U8" not in body
    finally:
        srv.shutdown(); srv.server_close(); t.join(5)


def test_plain_fp8_and_standalone_u8_unchanged(tmp_path):
    p = tmp_path / "y.safetensors"
    write(p, [("a.weight", "F8_E4M3", (2, 32), bytes([0x38]) * 64), ("b.other", "U8", (2,), b"\0\0")])
    ents = {e["name"]: e for e in read_safetensors(p)}
    assert "error" not in ents["a.weight"]
    assert "unsupported dtype 'U8'" in ents["b.other"]["error"]


@pytest.mark.parametrize("suf", ["_scale", ".scale"])
def test_nonstandard_scale_mismatch(tmp_path, suf):
    p = tmp_path / "n.safetensors"
    write(p, [("model.layers.0.w", "F8_E4M3", (4, 64), bytes([0x38]) * 256),
              ("model.layers.0.w" + suf, "U8", (3, 5), bytes([127]) * 15)])
    ents = list(read_safetensors(p))
    assert len(ents) == 1 and ents[0]["name"] == "model.layers.0.w"
    assert "scale shape mismatch" in ents[0]["error"] and "[4, 2]" in ents[0]["error"]
    assert "model.layers.0.w" + suf in ents[0]["error"]
    assert "unsupported dtype" not in ents[0]["error"]
    assert [h[0] for h in tensor_headers(p)] == ["model.layers.0.w"]


@pytest.mark.parametrize("suf", ["_scale", ".scale"])
def test_nonstandard_scale_valid_pair(tmp_path, suf):
    c = bytes(np.random.default_rng(1).integers(0, 0x70, 256, dtype=np.uint8))
    s = bytes([120, 127, 130, 140, 100, 127, 135, 118])
    p = tmp_path / "v.safetensors"
    write(p, [("w", "F8_E4M3", (4, 64), c), ("w" + suf, "U8", (4, 2), s)])
    ents = list(read_safetensors(p))
    assert [(e["name"], e["dtype"]) for e in ents] == [("w", "MXFP8")]
    shape, v = read_tensor(p, "w")
    assert shape == (4, 64)
    np.testing.assert_allclose(flat(v), np.array(ref(c, s, 4, 64)), rtol=1e-6)


def test_scale_suffix_priority(tmp_path):
    p = tmp_path / "p.safetensors"
    write(p, [("w", "F8_E4M3", (4, 64), bytes([0x38]) * 256),
              ("w_scale", "U8", (4, 2), bytes([127]) * 8),
              ("w.scale", "U8", (3, 5), bytes([127]) * 15)])
    names = {e["name"]: e for e in read_safetensors(p)}
    assert names["w"]["dtype"] == "MXFP8"


def test_weight_scale_keeps_priority(tmp_path):
    p = tmp_path / "q.safetensors"
    write(p, [("a.weight", "F8_E4M3", (4, 64), bytes([0x38]) * 256),
              ("a.weight_scale", "U8", (4, 2), bytes([127]) * 8),
              ("a.weight.scale", "U8", (3, 5), bytes([127]) * 15)])
    names = {e["name"]: e for e in read_safetensors(p)}
    assert names["a.weight"]["dtype"] == "MXFP8"
