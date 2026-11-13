import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from model_viz.readers import MAX_HEADER_BYTES, STATS_CHUNK, Bf16Values, count_nonfinite, read_tensor, read_values, gguf_tensor_count, read_gguf, read_safetensors


def write_st(path: Path, tensors: list[tuple[str, str, list[int], bytes]], header_override=None) -> Path:
    header: dict = {"__metadata__": {"format": "pt"}}
    blob = b""
    for name, dtype, shape, data in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(blob), len(blob) + len(data)]}
        blob += data
    if header_override:
        header_override(header)
    hb = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + blob)
    return path


def test_statistics_and_order(tmp_path):
    a = np.array([[1, 0], [0, 3]], dtype="<f4")
    b = np.array([1, 2, 3, 4], dtype="<f2")
    c = np.array([-2, 0, 2], dtype="i1")
    bf = (np.array([1.0, 2.0], dtype="<f4").view("<u4") >> 16).astype("<u2")
    p = write_st(tmp_path / "m.safetensors", [
        ("z", "F32", [2, 2], a.tobytes()),
        ("a", "F16", [4], b.tobytes()),
        ("m", "I8", [3], c.tobytes()),
        ("bf", "BF16", [2], bf.tobytes()),
    ])
    recs = list(read_safetensors(p))
    assert [r['name'] for r in recs] == ["z", "a", "m", "bf"]
    z = recs[0]
    assert z['dtype'] == "F32" and z['shape'] == [2, 2]
    assert z['mean'] == pytest.approx(1.0)
    assert z['std'] == pytest.approx(a.std())
    assert z['l2_norm'] == pytest.approx(np.sqrt(10))
    assert z['zero_fraction'] == 0.5
    assert recs[1]['mean'] == pytest.approx(2.5)
    assert recs[2]['zero_fraction'] == pytest.approx(1 / 3)
    assert recs[3]['mean'] == pytest.approx(1.5)


def test_malformed_header(tmp_path):
    p = tmp_path / "bad.safetensors"
    p.write_bytes(struct.pack("<Q", 5) + b"{nope")
    with pytest.raises(ValueError, match="JSON"):
        list(read_safetensors(p))


def test_header_too_large(tmp_path):
    p = tmp_path / "big.safetensors"
    p.write_bytes(struct.pack("<Q", MAX_HEADER_BYTES + 1) + b"{}")
    with pytest.raises(ValueError, match="exceeds"):
        list(read_safetensors(p))


def test_out_of_range_offsets(tmp_path):
    def bump(h):
        h["t"]["data_offsets"] = [0, 400]
    p = write_st(tmp_path / "o.safetensors", [("t", "F32", [2], b"\0" * 8)], bump)
    with pytest.raises(ValueError, match="outside"):
        list(read_safetensors(p))


def test_overlapping_offsets(tmp_path):
    def overlap(h):
        h["u"]["data_offsets"] = [4, 12]
    p = write_st(tmp_path / "v.safetensors", [
        ("t", "F32", [2], b"\0" * 8), ("u", "F32", [2], b"\0" * 8)], overlap)
    with pytest.raises(ValueError, match="overlap"):
        list(read_safetensors(p))


def test_generator_and_json(tmp_path):
    import inspect
    assert inspect.isgeneratorfunction(read_safetensors)
    p = write_st(tmp_path / "j.safetensors", [("t", "F32", [2], np.array([0, 4], "<f4").tobytes())])
    (rec,) = list(read_safetensors(p))
    d = json.loads(json.dumps(rec))
    assert d["shape"] == [2] and d["std"] == 2.0 and d["zero_fraction"] == 0.5
    assert d["l2_norm"] == 4.0 and set(d) == {"name", "dtype", "shape", "mean", "std", "l2_norm", "zero_fraction", "nonfinite_count"}


def test_header_order_differs_from_offset_order(tmp_path):
    p = tmp_path / "ord.safetensors"
    h = {"__metadata__": {}, "b": {"dtype": "I8", "shape": [1], "data_offsets": [1, 2]},
         "a": {"dtype": "I8", "shape": [1], "data_offsets": [0, 1]}}
    hb = json.dumps(h).encode()
    p.write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x01\x02")
    assert [r["name"] for r in read_safetensors(p)] == ["a", "b"]


def test_empty_tensor(tmp_path):
    p = write_st(tmp_path / "e.safetensors", [("e", "F32", [0, 3], b"")])
    (r,) = list(read_safetensors(p))
    assert r["shape"] == [0, 3] and r["mean"] == 0.0 and r["zero_fraction"] == 0.0


def test_lazy_open(tmp_path):
    gen = read_safetensors(tmp_path / "missing.safetensors")  # no error until next()
    with pytest.raises(FileNotFoundError):
        next(gen)


def test_span_mismatch(tmp_path):
    p = write_st(tmp_path / "s.safetensors", [("t", "F32", [3], b"\0" * 8)])
    with pytest.raises(ValueError, match="shape"):
        list(read_safetensors(p))


@pytest.mark.parametrize("bad", [["x"], {"x": 1}, 5, None])
def test_non_string_dtype(tmp_path, bad):
    p = write_st(
        tmp_path / "m.safetensors",
        [("a", "F32", [1], b"\0\0\0\0")],
        header_override=lambda h: h["a"].update(dtype=bad),
    )
    with pytest.raises(ValueError):
        list(read_safetensors(p))


def _s(x: str) -> bytes:
    return struct.pack("<Q", len(x)) + x.encode()


def build_gguf(tensors, kvs=b"", kv_count=0, version=3, align=32):
    """tensors: list of (name, dims_innermost_first, dtype_code, ndarray)."""
    head = b"GGUF" + struct.pack("<IQQ", version, len(tensors), kv_count) + kvs
    infos, blob = b"", b""
    for name, dims, dt, arr in tensors:
        data = arr.tobytes()
        infos += _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", dt, len(blob))
        blob += data + b"\0" * (-len(data) % align)
    head += infos
    return head + b"\0" * (-len(head) % align) + blob


def test_read_gguf_matches_numpy(tmp_path):
    a = np.arange(12, dtype="<f4").reshape(3, 4)
    b = np.array([0, 1.5, 0, -2], dtype="<f2")
    kv = _s("general.alignment") + struct.pack("<II", 4, 32) + _s("arr") + struct.pack("<IIQ", 9, 4, 3) + bytes(12)
    p = tmp_path / "m.gguf"
    p.write_bytes(build_gguf([("a", [4, 3], 0, a), ("b", [4], 1, b)], kv, 2))
    rows = list(read_gguf(p))
    assert gguf_tensor_count(p) == 2
    assert [r["name"] for r in rows] == ["a", "b"]
    assert rows[0]["shape"] == [3, 4] and rows[0]["dtype"] == "F32" and rows[1]["dtype"] == "F16"
    for r, arr in zip(rows, (a, b)):
        v = arr.astype(np.float64)
        assert r["mean"] == pytest.approx(v.mean())
        assert r["std"] == pytest.approx(v.std())
        assert r["l2_norm"] == pytest.approx(np.sqrt((v * v).sum()))
        assert r["zero_fraction"] == pytest.approx((v == 0).mean())


def _case(name):
    a = np.zeros(4, dtype="<f4")
    good = build_gguf([("a", [4], 0, a)])
    if name == "magic":
        return b"XXXX" + good[4:]
    if name == "version":
        return good[:4] + struct.pack("<I", 9) + good[8:]
    if name == "trunc":
        return good[:30]
    if name == "trunc_data":
        return good[:-20]
    if name == "huge_count":
        return good[:8] + struct.pack("<Q", 1 << 40) + good[16:]
    if name == "huge_str":
        return good[:24] + struct.pack("<Q", 1 << 50) + good[32:]
    if name == "dims":
        return build_gguf([("a", [1] * 5, 0, a[:1])])
    if name == "dtype":
        return build_gguf([("a", [4], 2, a)])
    if name == "offset_eof":
        g = bytearray(good)
        i = good.index(b"a") + 1 + 4 + 8 + 4
        g[i : i + 8] = struct.pack("<Q", 1 << 20)
        return bytes(g)
    if name == "size_mismatch":
        return build_gguf([("a", [100], 0, a)])
    if name == "overlap":
        two = build_gguf([("a", [4], 0, a), ("b", [4], 0, a)])
        g = bytearray(two)
        i = two.rindex(b"b") + 1 + 4 + 8 + 4
        g[i : i + 8] = struct.pack("<Q", 0)
        return bytes(g)
    raise AssertionError(name)


@pytest.mark.parametrize(
    "name", ["magic", "version", "trunc", "trunc_data", "huge_count", "huge_str", "dims", "dtype", "offset_eof", "size_mismatch", "overlap"]
)
def test_gguf_corrupt(tmp_path, name):
    p = tmp_path / "c.gguf"
    p.write_bytes(_case(name))
    with pytest.raises(ValueError):
        list(read_gguf(p))


@pytest.mark.parametrize("payload", [b"[" * 100000, b'{"a":' * 100000])
def test_deeply_nested_header(tmp_path, payload):
    p = tmp_path / "n.safetensors"
    p.write_bytes(struct.pack("<Q", len(payload)) + payload)
    with pytest.raises(ValueError, match="JSON"):
        list(read_safetensors(p))


def test_truncated_safetensors(tmp_path):
    p = tmp_path / "t.safetensors"
    p.write_bytes(struct.pack("<Q", 100) + b"{}")
    with pytest.raises(ValueError):
        list(read_safetensors(p))


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16", "I8"])
@pytest.mark.parametrize("n", [1000, (1 << 18) + 5000])
def test_non_finite_stats_match_numpy(dtype, n):
    from model_viz.readers import _stats_array, _storage, _to_f64

    rng = np.random.default_rng(1)
    if dtype == "I8":
        raw = rng.integers(-5, 5, n).astype("i1").tobytes()
    else:
        v = rng.standard_normal(n).astype(np.float32)
        v[::7] = np.nan
        v[3::11] = np.inf
        v[5::13] = -np.inf
        if dtype == "F32":
            raw = v.astype("<f4").tobytes()
        elif dtype == "F16":
            raw = v.astype("<f2").tobytes()
        else:
            raw = (v.view(np.uint32) >> 16).astype("<u2").tobytes()
    st = _storage(raw, dtype)
    d = _stats_array("t", dtype, (n,), st)
    vals = _to_f64(st, dtype)
    f = vals[np.isfinite(vals)]
    assert d["nonfinite_count"] == n - f.size
    if dtype != "I8":
        assert d["nonfinite_count"] > 0
    assert d["mean"] == pytest.approx(f.mean(), rel=1e-9, abs=1e-12)
    assert d["std"] == pytest.approx(f.std(), rel=1e-9)
    assert d["l2_norm"] == pytest.approx(np.sqrt((f * f).sum()), rel=1e-9)
    assert all(np.isfinite(d[k]) for k in ("mean", "std", "l2_norm"))


def _ref(dtype, c):
    s = -1.0 if c & 0x80 else 1.0
    if dtype == "F8_E4M3":
        e, m, mb, bias = (c >> 3) & 15, c & 7, 3, 7
        if e == 15 and m == 7:
            return math.nan
    else:
        e, m, mb, bias = (c >> 2) & 31, c & 3, 2, 15
        if e == 31:
            return s * math.inf if m == 0 else math.nan
    if e == 0:
        return s * math.ldexp(m, 1 - bias - mb)
    return s * math.ldexp(m + (1 << mb), e - bias - mb)


FP8 = ["F8_E4M3", "F8_E5M2"]


@pytest.mark.parametrize("dt", FP8)
def test_fp8_decode_all_codes(tmp_path, dt):
    p = write_st(tmp_path / "f.safetensors", [("t", dt, [256], bytes(range(256)))])
    got = np.asarray(read_tensor(p, "t")[1])
    ref = np.array([_ref(dt, c) for c in range(256)])
    np.testing.assert_array_equal(got, ref.astype(np.float32))
    assert np.signbit(got[0x80]) and not np.signbit(got[0])
    if dt == "F8_E4M3":
        assert got[0x7E] == 448 and np.isnan(got[0x7F]) and np.isnan(got[0xFF]) and not np.isinf(got).any()
    else:
        assert got[0x7B] == 57344 and got[0x7C] == math.inf and got[0xFC] == -math.inf and np.isnan(got[0x7D])


@pytest.mark.parametrize("dt", FP8)
def test_fp8_stats(tmp_path, dt):
    codes = [0x38, 0x80, 0x00, 0x7F, 0x7C, 0xB8]
    p = write_st(tmp_path / "f.safetensors", [("t", dt, [6], bytes(codes))])
    r = list(read_safetensors(p))[0]
    vals = np.array([_ref(dt, c) for c in codes])
    fin = vals[np.isfinite(vals)]
    assert r["dtype"] == dt
    assert r["nonfinite_count"] == int((~np.isfinite(vals)).sum())
    assert r["mean"] == pytest.approx(fin.mean())
    assert r["std"] == pytest.approx(fin.std())
    assert r["l2_norm"] == pytest.approx(np.sqrt((fin**2).sum()))
    assert r["zero_fraction"] == pytest.approx(2 / 6)


@pytest.mark.parametrize("dt", FP8)
def test_fp8_stats_chunked(tmp_path, dt):
    pat = [0x38, 0x40, 0xC1, 0x7F, 0x7C, 0x00, 0x80, 0x05]
    n = STATS_CHUNK * 2 + 5
    data = bytes(pat[i % len(pat)] for i in range(n))
    p = write_st(tmp_path / "f.safetensors", [("t", dt, [n], data)])
    r = list(read_safetensors(p))[0]
    vals = np.array([_ref(dt, c) for c in data])
    fin = vals[np.isfinite(vals)]
    assert r["nonfinite_count"] == n - fin.size
    assert r["mean"] == pytest.approx(fin.mean())
    assert r["std"] == pytest.approx(fin.std())
    assert r["zero_fraction"] == pytest.approx((vals == 0).sum() / n)


@pytest.mark.parametrize("dt", FP8)
@pytest.mark.parametrize("size", [3, 5])
def test_fp8_bad_size(tmp_path, dt, size):
    p = write_st(tmp_path / "f.safetensors", [("t", dt, [4], bytes(size))])
    with pytest.raises(ValueError):
        list(read_safetensors(p))


@pytest.mark.parametrize("dt", FP8)
def test_fp8_lazy(tmp_path, dt):
    p = write_st(tmp_path / "f.safetensors", [("t", dt, [256], bytes(range(256)))])
    ref = np.array([_ref(dt, c) for c in range(256)], dtype=np.float32)
    v = read_tensor(p, "t")[1]
    w = list(read_values(p))[0][2]
    for x in (v, w):
        assert isinstance(x, Bf16Values) and x.size == 256
        np.testing.assert_array_equal(x.take([0, 255, 126]), ref[[0, 255, 126]])
        assert count_nonfinite(x) == int((~np.isfinite(ref)).sum())


_Q = {"Q4_K": (12, 256, 144), "Q6_K": (14, 256, 210)}


def _hybrid_gguf(align=32, align_u64=False, strip_last_pad=False, last_q6k=False):
    def payload(kind, n):
        if kind in _Q:
            _, be, bb = _Q[kind]
            return np.random.default_rng(n).integers(0, 255, n // be * bb, dtype=np.uint8), _Q[kind][0]
        if kind == "BF16":
            return np.zeros(n, dtype="<u2"), 30
        return np.zeros(n, dtype="<f4"), 0

    spec = [
        ("token_embd.weight", [512, 8], "Q4_K"),
        ("blk.0.attn_q.weight", [256, 4], "Q4_K"),
        ("blk.1.ffn_down.weight", [512, 4], "Q6_K"),
        ("blk.2.ssm_a", [5], "BF16"),
        ("blk.2.attn_norm.weight", [7], "F32"),
        ("blk.2.ffn_down.weight", [256, 2, 3], "Q6_K"),
        ("blk.2.ffn_down_shexp.weight", [768, 2], "Q6_K"),
    ]
    if last_q6k:
        spec.append(("output.weight", [256, 3], "Q6_K"))
    tensors = []
    for name, dims, kind in spec:
        arr, dt = payload(kind, int(np.prod(dims)))
        tensors.append((name, dims, dt, arr))
    akv = _s("general.alignment") + (struct.pack("<IQ", 10, align) if align_u64 else struct.pack("<II", 4, align))
    pre = _s("a.b") + struct.pack("<I?", 7, True) + _s("a.f") + struct.pack("<Id", 12, 1.5)
    arr = _s("tok") + struct.pack("<IIQ", 9, 8, 2) + _s("xy") + _s("z")
    kvs = pre + akv + arr + _s("a.c") + struct.pack("<Id", 12, 2.5)
    data = build_gguf(tensors, kvs, 5, align=align)
    if strip_last_pad:
        data = data[: len(data) - (-len(tensors[-1][3].tobytes()) % align)]
    return data, tensors


# Issue #160 finding: NOT reproduced; these are guards, not a fix. Ruled out by reading
# _parse_gguf: data_base uses the logical f.tell() (buffered reads do not skew it), Q4_K/Q6_K
# block sizes (144/210 bytes per 256) match ggml, N-D shapes multiply correctly, and the
# alignment/trailing-pad/Q6_K-last layouts below parse. Unverified: whether the real file is
# truncated (an incomplete download gives exactly this error) or its dtype differs.
@pytest.mark.parametrize("align", [32, 64])
@pytest.mark.parametrize("u64", [False, True])
@pytest.mark.parametrize("strip", [False, True])
@pytest.mark.parametrize("last_q6k", [False, True])
def test_hybrid_gguf_layouts(tmp_path, align, u64, strip, last_q6k):
    data, tensors = _hybrid_gguf(align, u64, strip, last_q6k)
    p = tmp_path / "h.gguf"
    p.write_bytes(data)
    rows = list(read_gguf(p))
    assert [r["name"] for r in rows] == [t[0] for t in tensors]
    for r, t in zip(rows, tensors):
        assert r["shape"] == list(reversed(t[1]))


def test_hybrid_gguf_truncated_still_raises(tmp_path):
    data, tensors = _hybrid_gguf(strip_last_pad=True, last_q6k=True)
    p = tmp_path / "t.gguf"
    p.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="past end of file"):
        list(read_gguf(p))


# --- undecodable dtype (issue 162) ---
def _u16(tmp_path, name="u.safetensors"):
    from goal.synth import write_safetensors_raw
    p = tmp_path / name
    write_safetensors_raw(p, [("ok", "F32", (4, 4), np.arange(16, dtype="<f4").tobytes()),
                              ("odd", "U16", (8,), struct.pack("<8H", *range(8)))])
    return p


def test_undecodable_row_and_skips(tmp_path):
    from model_viz.readers import UnsupportedDtype, safetensors_tensor_count, tensor_headers, read_kurtosis
    p = _u16(tmp_path)
    rows = list(read_safetensors(p))
    assert "mean" in rows[0] and rows[0]["name"] == "ok"
    assert set(rows[1]) == {"name", "dtype", "shape", "error"}
    assert rows[1]["dtype"] == "U16" and rows[1]["shape"] == [8]
    assert safetensors_tensor_count(p) == 2
    assert [n for n, _, _ in read_values(p)] == ["ok"]
    assert len(list(read_kurtosis(p))) == 1
    with pytest.raises(UnsupportedDtype):
        read_tensor(p, "odd")
    assert read_tensor(p, "ok") is not None and read_tensor(p, "nope") is None
    assert len(tensor_headers(p)) == 2
    assert [h[0] for h in tensor_headers(p, decodable_only=True)] == ["ok"]


def test_undecodable_sharded(tmp_path):
    p = _u16(tmp_path, "s1.safetensors")
    idx = tmp_path / "model.safetensors.index.json"
    idx.write_text(json.dumps({"weight_map": {"ok": "s1.safetensors", "odd": "s1.safetensors"}}))
    assert any("error" in r for r in read_safetensors(idx))


def test_undecodable_corrupt_still_rejected(tmp_path):
    two = struct.pack("<8H", *range(8))
    p = write_st(tmp_path / "a.safetensors", [("t", "U16", [8], two)],
                 header_override=lambda h: h.update(t={"dtype": "U16", "shape": [8], "data_offsets": [0, 99]}))
    with pytest.raises(ValueError):
        list(read_safetensors(p))
    p = write_st(tmp_path / "b.safetensors", [("t", "U16", [8], two)],
                 header_override=lambda h: h.update(u={"dtype": "U16", "shape": [4], "data_offsets": [8, 16]}))
    with pytest.raises(ValueError):
        list(read_safetensors(p))
    p = write_st(tmp_path / "c.safetensors", [("t", "F32", [8], two)])
    with pytest.raises(ValueError):
        list(read_safetensors(p))


def test_ungrouped_u8_is_undecodable_row(tmp_path):
    from goal.synth import write_safetensors_raw
    from model_viz.readers import UnsupportedDtype, tensor_headers
    p = tmp_path / "u8.safetensors"
    write_safetensors_raw(p, [("ok", "F32", (4, 4), np.arange(16, dtype="<f4").tobytes()),
                              ("m.csf32_a", "U8", (4, 4), bytes(16))])
    rows = list(read_safetensors(p))
    assert "mean" in rows[0]
    assert rows[1]["dtype"] == "U8" and "error" in rows[1]
    assert [h[0] for h in tensor_headers(p, decodable_only=True)] == ["ok"]
    assert [n for n, _, _ in read_values(p)] == ["ok"]
    with pytest.raises(UnsupportedDtype):
        read_tensor(p, "m.csf32_a")
