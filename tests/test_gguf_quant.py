import struct
import threading

import numpy as np
import pytest

from model_viz import gguf_quant
from model_viz.gguf_quant import STATS_CHUNK, dequant_blocks
from model_viz.readers import count_nonfinite, read_gguf, read_tensor, read_values
from model_viz.server import make_server
from model_viz.shape import sample_tensor
from tests.test_readers import build_gguf
from tests.test_server import req

F32, F16, Q4_0, Q8_0, BF16 = 0, 1, 2, 8, 30


def u8(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.uint8)


Q8_BLOCK = bytes([0x00, 0x38]) + bytes(np.arange(-16, 16, dtype=np.int8).view(np.uint8))  # d=0.5
Q8_REF = 0.5 * np.arange(-16, 16, dtype=np.float32)
Q4_BLOCK = bytes([0x00, 0x40]) + bytes(j | ((15 - j) << 4) for j in range(16))  # d=2.0
Q4_REF = np.array([2.0 * (j - 8) for j in range(16)] + [2.0 * (15 - j - 8) for j in range(16)], dtype=np.float32)


def write(tmp_path, tensors, name="m.gguf"):
    p = tmp_path / name
    p.write_bytes(build_gguf(tensors))
    return p


def test_hand_computed_blocks(tmp_path):
    assert np.array_equal(dequant_blocks("Q8_0", u8(Q8_BLOCK)), Q8_REF)
    assert np.array_equal(dequant_blocks("Q4_0", u8(Q4_BLOCK)), Q4_REF)
    zero = bytes(2) + Q8_BLOCK[2:]
    p = write(tmp_path, [("a", [64], Q8_0, u8(Q8_BLOCK + zero)), ("b", [32, 2], Q4_0, u8(Q4_BLOCK * 2))])
    vals = {n: np.asarray(v) for n, _, v in read_values(p)}
    assert np.array_equal(vals["a"], np.concatenate([Q8_REF, np.zeros(32, np.float32)]))
    assert np.array_equal(vals["b"], np.tile(Q4_REF, 2))


def test_bf16_and_mixed_stats(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.1, 64 * 8).astype(np.float32)
    bf = (x.view(np.uint32) >> 16).astype("<u2")
    q8 = np.concatenate([u8(Q8_BLOCK)] * 16)
    q4 = np.concatenate([u8(Q4_BLOCK)] * 16)
    p = write(tmp_path, [
        ("f32", [64, 8], F32, x), ("f16", [64, 8], F16, x.astype("<f2")), ("bf", [64, 8], BF16, bf),
        ("q8", [64, 8], Q8_0, q8), ("q4", [64, 8], Q4_0, q4)])
    rows = list(read_gguf(p))
    assert [r["dtype"] for r in rows] == ["F32", "F16", "BF16", "Q8_0", "Q4_0"]
    refs = [x, x.astype("<f2"), (bf.astype(np.uint32) << 16).view(np.float32), np.tile(Q8_REF, 16), np.tile(Q4_REF, 16)]
    for r, ref in zip(rows, refs):
        ref = ref.astype(np.float64)
        assert r["shape"] == [8, 64]
        assert r["mean"] == pytest.approx(ref.mean(), rel=1e-6, abs=1e-12)
        assert r["std"] == pytest.approx(ref.std(), rel=1e-6)
        assert r["l2_norm"] == pytest.approx(np.sqrt((ref * ref).sum()), rel=1e-6)
        assert r["zero_fraction"] == pytest.approx((ref == 0).mean())


@pytest.mark.parametrize("dt", [13, 10, 3, 99])
def test_unsupported_types(tmp_path, dt):
    p = write(tmp_path, [("a", [32], dt, np.zeros(256, np.uint8))])
    with pytest.raises(ValueError, match="unsupported GGUF dtype"):
        list(read_gguf(p))


def test_rejections(tmp_path):
    full = build_gguf([("a", [64], Q8_0, u8(Q8_BLOCK * 2))])
    (tmp_path / "t.gguf").write_bytes(full[:-40])
    with pytest.raises(ValueError, match="past end"):
        list(read_gguf(tmp_path / "t.gguf"))
    for dims, dt in (([33], Q8_0), ([16, 2], Q4_0), ([48], Q4_0)):
        p = write(tmp_path, [("a", dims, dt, np.zeros(200, np.uint8))])
        with pytest.raises(ValueError, match="multiple of 32"):
            list(read_gguf(p))
    # second tensor's offset (32) lies inside the first 68-byte Q8_0 tensor
    data = build_gguf([("a", [64], Q8_0, u8(Q8_BLOCK * 2)), ("b", [32], Q8_0, u8(Q8_BLOCK))])
    i = data.rindex(struct.pack("<IQ", Q8_0, 96))
    (tmp_path / "o.gguf").write_bytes(data[:i] + struct.pack("<IQ", Q8_0, 32) + data[i + 12:])
    with pytest.raises(ValueError, match="overlaps"):
        list(read_gguf(tmp_path / "o.gguf"))
    i = data.index(struct.pack("<IQ", Q8_0, 0))
    (tmp_path / "m.gguf").write_bytes(data[:i] + struct.pack("<IQ", Q8_0, 7) + data[i + 12:])
    with pytest.raises(ValueError, match="aligned"):
        list(read_gguf(tmp_path / "m.gguf"))


def test_big_tensor_is_lazy(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    rows, cols = 6000, 64
    nb = rows * cols // 32
    q = rng.integers(-128, 128, (nb, 32), dtype=np.int8)
    d = rng.normal(0, 0.05, nb).astype("<f2")
    raw = np.concatenate([d.view(np.uint8).reshape(nb, 2), q.view(np.uint8)], axis=1)
    ref = (d.astype(np.float32)[:, None] * q.astype(np.float32)).reshape(-1)
    assert ref.size > STATS_CHUNK
    p = write(tmp_path, [("w", [cols, rows], Q8_0, raw.reshape(-1))])
    calls = []
    orig = gguf_quant.dequant_blocks
    monkeypatch.setattr(gguf_quant, "dequant_blocks", lambda dt, r: (calls.append(np.asarray(r).size // 34), orig(dt, r))[1])
    shape, values = read_tensor(p, "w")
    pts, bad = sample_tensor(shape, values)
    expect, ebad = sample_tensor(shape, ref)
    assert pts == expect and bad == ebad == 0
    assert max(calls) <= STATS_CHUNK // 32 and max(calls) < nb
    assert sum(calls) < 2 * nb
    chunks = list(values.iter_chunks())
    assert all(c.size % 32 == 0 and c.size <= STATS_CHUNK for c in chunks)
    assert np.array_equal(np.concatenate(chunks), ref)


def test_nonfinite_scale(tmp_path):
    blk = bytes([0xFE, 0x7E]) + Q8_BLOCK[2:]
    p = write(tmp_path, [("a", [64], Q8_0, u8(Q8_BLOCK + blk))])
    _, _, v = next(iter(read_values(p)))
    assert count_nonfinite(v) == 32
    assert next(read_gguf(p))["nonfinite_count"] == 32


def test_server_mixed(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "mix.gguf").write_bytes(build_gguf([
        ("w32", [32, 2], F32, np.arange(64, dtype="<f4")), ("q8", [32], Q8_0, u8(Q8_BLOCK)),
        ("q4", [32], Q4_0, u8(Q4_BLOCK))]))
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    b = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, rows, _ = req(b + "/api/models/mix/tensors")
        assert st == 200
        by = {r["name"]: r for r in rows}
        assert by["q8"]["dtype"] == "Q8_0" and by["q4"]["dtype"] == "Q4_0"
        assert by["q8"]["mean"] == pytest.approx(Q8_REF.mean()) and by["q4"]["l2_norm"] == pytest.approx(np.linalg.norm(Q4_REF))
        st, sh, _ = req(b + "/api/models/mix/shape")
        assert st == 200 and "q8" in str(sh) and "q4" in str(sh)
        import urllib.request
        with urllib.request.urlopen(b + "/api/models/mix/render.png?tensor=q4") as r:
            assert r.read(4) == b"\x89PNG"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


# ---- K-quants: independent per-element reference decoders ----
Q4_K, Q6_K = 12, 14
KBB = {"Q4_K": 144, "Q6_K": 210}
KCODE = {"Q4_K": Q4_K, "Q6_K": Q6_K}


def _h(b):
    return float(np.frombuffer(bytes(b), dtype="<f2")[0])


def ref_q4k(blk):
    d, dmin = np.float32(_h(blk[0:2])), np.float32(_h(blk[2:4]))
    q = blk[4:16]

    def sm(j):
        if j < 4:
            return q[j] & 63, q[j + 4] & 63
        return (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)

    out = []
    for g in range(4):  # 64 elements per 32 qs bytes
        qs = blk[16 + 32 * g : 48 + 32 * g]
        for half in range(2):
            s, m = sm(2 * g + half)
            for l in range(32):
                v = (qs[l] & 15) if half == 0 else (qs[l] >> 4)
                out.append(np.float32(d * np.float32(s)) * np.float32(v) - np.float32(dmin * np.float32(m)))
    return out


def ref_q6k(blk):
    ql, qh, sc = blk[0:128], blk[128:192], np.frombuffer(bytes(blk[192:208]), dtype=np.int8)
    d = np.float32(_h(blk[208:210]))
    out = [0.0] * 256
    for h in range(2):
        for l in range(32):
            a, b = ql[64 * h + l], ql[64 * h + l + 32]
            c = qh[32 * h + l]
            qs = [(a & 15) | (((c >> 0) & 3) << 4), (b & 15) | (((c >> 2) & 3) << 4),
                  (a >> 4) | (((c >> 4) & 3) << 4), (b >> 4) | (((c >> 6) & 3) << 4)]
            for k in range(4):
                e = 128 * h + 32 * k + l
                out[e] = np.float32(d * np.float32(sc[8 * h + 2 * k + l // 16])) * np.float32(qs[k] - 32)
    return out


REF = {"Q4_K": ref_q4k, "Q6_K": ref_q6k}
DOFF = {"Q4_K": (0, 4), "Q6_K": (208, 210)}


def rand_blocks(kind, nb, seed=1):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (nb, KBB[kind]), dtype=np.uint8)
    for i in range(nb):
        for off in (DOFF[kind][0], DOFF[kind][0] + 2) if kind == "Q4_K" else (208,):
            raw[i, off : off + 2] = np.frombuffer(np.float16(rng.normal(0, 0.05)).tobytes(), dtype=np.uint8)
    return raw


def ref_all(kind, raw):
    return np.array([v for b in raw for v in REF[kind](bytes(b))], dtype=np.float32)


@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
def test_kquant_dequant_and_reads(tmp_path, kind):
    raw = rand_blocks(kind, 6)
    ref = ref_all(kind, raw)
    assert np.allclose(dequant_blocks(kind, raw[:3]), ref[:768], rtol=1e-6, atol=0)
    p = write(tmp_path, [("w", [512, 3], KCODE[kind], raw.reshape(-1))])
    r = next(read_gguf(p))
    v = ref.astype(np.float64)
    assert r["dtype"] == kind and r["shape"] == [3, 512]
    assert r["mean"] == pytest.approx(v.mean(), rel=1e-5, abs=1e-9)
    assert r["std"] == pytest.approx(v.std(), rel=1e-5)
    assert r["l2_norm"] == pytest.approx(np.sqrt((v * v).sum()), rel=1e-5)
    assert r["zero_fraction"] == pytest.approx((v == 0).mean())
    _, _, vals = next(iter(read_values(p)))
    rng = np.random.default_rng(3)
    idx = np.concatenate([rng.integers(0, 1536, 2000), [0, 1535, 255, 256, 511, 512]])
    assert np.allclose(vals.take(idx), ref[idx], rtol=1e-6, atol=0)
    assert vals.take(idx[:12].reshape(3, 4)).shape == (3, 4)
    assert vals.take([]).size == 0
    with pytest.raises(IndexError):
        vals.take([1536])
    chunks = list(vals.iter_chunks(elems=300))
    assert all(c.size % 256 == 0 for c in chunks[:-1])
    assert np.allclose(np.concatenate(chunks), ref, rtol=1e-6, atol=0)


@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
def test_kquant_lazy(tmp_path, monkeypatch, kind):
    nb = STATS_CHUNK // 256 * 2 + 5
    raw = rand_blocks(kind, nb, 5)
    p = write(tmp_path, [("w", [256, nb], KCODE[kind], raw.reshape(-1))])
    calls = []
    orig = gguf_quant.dequant_blocks
    monkeypatch.setattr(gguf_quant, "dequant_blocks", lambda dt, r: (calls.append(np.asarray(r).size), orig(dt, r))[1])
    r = next(read_gguf(p))
    assert r["shape"] == [nb, 256]
    assert calls and max(calls) <= STATS_CHUNK // 256 * KBB[kind]
    assert all(c % KBB[kind] == 0 for c in calls)


@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
def test_kquant_rejections(tmp_path, kind):
    raw = rand_blocks(kind, 2)
    for dims in ([300], [128, 2]):
        p = write(tmp_path, [("w", dims, KCODE[kind], raw.reshape(-1))])
        with pytest.raises(ValueError, match="multiple of 256"):
            next(read_gguf(p))
    p = write(tmp_path, [("w", [512], KCODE[kind], raw.reshape(-1))])
    p.write_bytes(p.read_bytes()[:-200])
    with pytest.raises(ValueError, match="past end"):
        next(read_gguf(p))
    data = build_gguf([("a", [4], F32, np.zeros(4, "<f4")), ("w", [256], KCODE[kind], raw[0])], align=16)
    (tmp_path / "al2.gguf").write_bytes(data)  # offset 16, but the file's alignment is 32
    with pytest.raises(ValueError, match="aligned"):
        list(read_gguf(tmp_path / "m.gguf"))


def test_big_tensor_is_lazy(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    rows, cols = 6000, 64
    nb = rows * cols // 32
    q = rng.integers(-128, 128, (nb, 32), dtype=np.int8)
    d = rng.normal(0, 0.05, nb).astype("<f2")
    raw = np.concatenate([d.view(np.uint8).reshape(nb, 2), q.view(np.uint8)], axis=1)
    ref = (d.astype(np.float32)[:, None] * q.astype(np.float32)).reshape(-1)
    assert ref.size > STATS_CHUNK
    p = write(tmp_path, [("w", [cols, rows], Q8_0, raw.reshape(-1))])
    calls = []
    orig = gguf_quant.dequant_blocks
    monkeypatch.setattr(gguf_quant, "dequant_blocks", lambda dt, r: (calls.append(np.asarray(r).size // 34), orig(dt, r))[1])
    shape, values = read_tensor(p, "w")
    pts, bad = sample_tensor(shape, values)
    expect, ebad = sample_tensor(shape, ref)
    assert pts == expect and bad == ebad == 0
    assert max(calls) <= STATS_CHUNK // 32 and max(calls) < nb
    assert sum(calls) < 2 * nb
    chunks = list(values.iter_chunks())
    assert all(c.size % 32 == 0 and c.size <= STATS_CHUNK for c in chunks)
    assert np.array_equal(np.concatenate(chunks), ref)


def test_nonfinite_scale(tmp_path):
    blk = bytes([0xFE, 0x7E]) + Q8_BLOCK[2:]
    p = write(tmp_path, [("a", [64], Q8_0, u8(Q8_BLOCK + blk))])
    _, _, v = next(iter(read_values(p)))
    assert count_nonfinite(v) == 32
    assert next(read_gguf(p))["nonfinite_count"] == 32


def test_server_mixed(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "mix.gguf").write_bytes(build_gguf([
        ("w32", [32, 2], F32, np.arange(64, dtype="<f4")), ("q8", [32], Q8_0, u8(Q8_BLOCK)),
        ("q4", [32], Q4_0, u8(Q4_BLOCK))]))
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    b = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, rows, _ = req(b + "/api/models/mix/tensors")
        assert st == 200
        by = {r["name"]: r for r in rows}
        assert by["q8"]["dtype"] == "Q8_0" and by["q4"]["dtype"] == "Q4_0"
        assert by["q8"]["mean"] == pytest.approx(Q8_REF.mean()) and by["q4"]["l2_norm"] == pytest.approx(np.linalg.norm(Q4_REF))
        st, sh, _ = req(b + "/api/models/mix/shape")
        assert st == 200 and "q8" in str(sh) and "q4" in str(sh)
        import urllib.request
        with urllib.request.urlopen(b + "/api/models/mix/render.png?tensor=q4") as r:
            assert r.read(4) == b"\x89PNG"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


# ---- K-quants: independent per-element reference decoders ----
Q4_K, Q6_K = 12, 14
KBB = {"Q4_K": 144, "Q6_K": 210}
KCODE = {"Q4_K": Q4_K, "Q6_K": Q6_K}


def _h(b):
    return float(np.frombuffer(bytes(b), dtype="<f2")[0])


def ref_q4k(blk):
    d, dmin = np.float32(_h(blk[0:2])), np.float32(_h(blk[2:4]))
    q = blk[4:16]

    def sm(j):
        if j < 4:
            return q[j] & 63, q[j + 4] & 63
        return (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)

    out = []
    for g in range(4):  # 64 elements per 32 qs bytes
        qs = blk[16 + 32 * g : 48 + 32 * g]
        for half in range(2):
            s, m = sm(2 * g + half)
            for l in range(32):
                v = (qs[l] & 15) if half == 0 else (qs[l] >> 4)
                out.append(np.float32(d * np.float32(s)) * np.float32(v) - np.float32(dmin * np.float32(m)))
    return out


def ref_q6k(blk):
    ql, qh, sc = blk[0:128], blk[128:192], np.frombuffer(bytes(blk[192:208]), dtype=np.int8)
    d = np.float32(_h(blk[208:210]))
    out = [0.0] * 256
    for h in range(2):
        for l in range(32):
            a, b = ql[64 * h + l], ql[64 * h + l + 32]
            c = qh[32 * h + l]
            qs = [(a & 15) | (((c >> 0) & 3) << 4), (b & 15) | (((c >> 2) & 3) << 4),
                  (a >> 4) | (((c >> 4) & 3) << 4), (b >> 4) | (((c >> 6) & 3) << 4)]
            for k in range(4):
                e = 128 * h + 32 * k + l
                out[e] = np.float32(d * np.float32(sc[8 * h + 2 * k + l // 16])) * np.float32(qs[k] - 32)
    return out


REF = {"Q4_K": ref_q4k, "Q6_K": ref_q6k}
DOFF = {"Q4_K": (0, 4), "Q6_K": (208, 210)}


def rand_blocks(kind, nb, seed=1):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (nb, KBB[kind]), dtype=np.uint8)
    for i in range(nb):
        for off in (DOFF[kind][0], DOFF[kind][0] + 2) if kind == "Q4_K" else (208,):
            raw[i, off : off + 2] = np.frombuffer(np.float16(rng.normal(0, 0.05)).tobytes(), dtype=np.uint8)
    return raw


def ref_all(kind, raw):
    return np.array([v for b in raw for v in REF[kind](bytes(b))], dtype=np.float32)


@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
def test_kquant_dequant_and_reads(tmp_path, kind):
    raw = rand_blocks(kind, 6)
    ref = ref_all(kind, raw)
    assert np.allclose(dequant_blocks(kind, raw[:3]), ref[:768], rtol=1e-6, atol=0)
    p = write(tmp_path, [("w", [512, 3], KCODE[kind], raw.reshape(-1))])
    r = next(read_gguf(p))
    v = ref.astype(np.float64)
    assert r["dtype"] == kind and r["shape"] == [3, 512]
    assert r["mean"] == pytest.approx(v.mean(), rel=1e-5, abs=1e-9)
    assert r["std"] == pytest.approx(v.std(), rel=1e-5)
    assert r["l2_norm"] == pytest.approx(np.sqrt((v * v).sum()), rel=1e-5)
    assert r["zero_fraction"] == pytest.approx((v == 0).mean())
    _, _, vals = next(iter(read_values(p)))
    rng = np.random.default_rng(3)
    idx = np.concatenate([rng.integers(0, 1536, 2000), [0, 1535, 255, 256, 511, 512]])
    assert np.allclose(vals.take(idx), ref[idx], rtol=1e-6, atol=0)
    assert vals.take(idx[:12].reshape(3, 4)).shape == (3, 4)
    assert vals.take([]).size == 0
    with pytest.raises(IndexError):
        vals.take([1536])
    chunks = list(vals.iter_chunks(elems=300))
    assert all(c.size % 256 == 0 for c in chunks[:-1])
    assert np.allclose(np.concatenate(chunks), ref, rtol=1e-6, atol=0)


@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
def test_kquant_lazy(tmp_path, monkeypatch, kind):
    nb = STATS_CHUNK // 256 * 2 + 5
    raw = rand_blocks(kind, nb, 5)
    p = write(tmp_path, [("w", [256, nb], KCODE[kind], raw.reshape(-1))])
    calls = []
    orig = gguf_quant.dequant_blocks
    monkeypatch.setattr(gguf_quant, "dequant_blocks", lambda dt, r: (calls.append(np.asarray(r).size), orig(dt, r))[1])
    r = next(read_gguf(p))
    assert r["shape"] == [nb, 256]
    assert calls and max(calls) <= STATS_CHUNK // 256 * KBB[kind]
    assert all(c % KBB[kind] == 0 for c in calls)


@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
def test_kquant_rejections(tmp_path, kind):
    raw = rand_blocks(kind, 2)
    for dims in ([300], [128, 2]):
        p = write(tmp_path, [("w", dims, KCODE[kind], raw.reshape(-1))])
        with pytest.raises(ValueError, match="multiple of 256"):
            next(read_gguf(p))
    p = write(tmp_path, [("w", [512], KCODE[kind], raw.reshape(-1))])
    p.write_bytes(p.read_bytes()[:-200])
    with pytest.raises(ValueError, match="past end"):
        next(read_gguf(p))
    data = build_gguf([("a", [4], F32, np.zeros(4, "<f4")), ("w", [256], KCODE[kind], raw[0])], align=16)
    (tmp_path / "al2.gguf").write_bytes(data)  # offset 16, but the file's alignment is 32
    with pytest.raises(ValueError, match="aligned"):
        list(read_gguf(tmp_path / "m.gguf"))


def test_big_tensor_is_lazy(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    rows, cols = 6000, 64
    nb = rows * cols // 32
    q = rng.integers(-128, 128, (nb, 32), dtype=np.int8)
    d = rng.normal(0, 0.05, nb).astype("<f2")
    raw = np.concatenate([d.view(np.uint8).reshape(nb, 2), q.view(np.uint8)], axis=1)
    ref = (d.astype(np.float32)[:, None] * q.astype(np.float32)).reshape(-1)
    assert ref.size > STATS_CHUNK
    p = write(tmp_path, [("w", [cols, rows], Q8_0, raw.reshape(-1))])
    calls = []
    orig = gguf_quant.dequant_blocks
    monkeypatch.setattr(gguf_quant, "dequant_blocks", lambda dt, r: (calls.append(np.asarray(r).size // 34), orig(dt, r))[1])
    shape, values = read_tensor(p, "w")
    pts, bad = sample_tensor(shape, values)
    expect, ebad = sample_tensor(shape, ref)
    assert pts == expect and bad == ebad == 0
    assert max(calls) <= STATS_CHUNK // 32 and max(calls) < nb
    assert sum(calls) < 2 * nb
    chunks = list(values.iter_chunks())
    assert all(c.size % 32 == 0 and c.size <= STATS_CHUNK for c in chunks)
    assert np.array_equal(np.concatenate(chunks), ref)


def test_nonfinite_scale(tmp_path):
    blk = bytes([0xFE, 0x7E]) + Q8_BLOCK[2:]
    p = write(tmp_path, [("a", [64], Q8_0, u8(Q8_BLOCK + blk))])
    _, _, v = next(iter(read_values(p)))
    assert count_nonfinite(v) == 32
    assert next(read_gguf(p))["nonfinite_count"] == 32


def test_server_mixed(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "mix.gguf").write_bytes(build_gguf([
        ("w32", [32, 2], F32, np.arange(64, dtype="<f4")), ("q8", [32], Q8_0, u8(Q8_BLOCK)),
        ("q4", [32], Q4_0, u8(Q4_BLOCK))]))
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    b = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, rows, _ = req(b + "/api/models/mix/tensors")
        assert st == 200
        by = {r["name"]: r for r in rows}
        assert by["q8"]["dtype"] == "Q8_0" and by["q4"]["dtype"] == "Q4_0"
        assert by["q8"]["mean"] == pytest.approx(Q8_REF.mean()) and by["q4"]["l2_norm"] == pytest.approx(np.linalg.norm(Q4_REF))
        st, sh, _ = req(b + "/api/models/mix/shape")
        assert st == 200 and "q8" in str(sh) and "q4" in str(sh)
        import urllib.request
        with urllib.request.urlopen(b + "/api/models/mix/render.png?tensor=q4") as r:
            assert r.read(4) == b"\x89PNG"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


# ---- K-quants: independent per-element reference decoders ----
Q4_K, Q6_K = 12, 14
KBB = {"Q4_K": 144, "Q6_K": 210}
KCODE = {"Q4_K": Q4_K, "Q6_K": Q6_K}


def _h(b):
    return float(np.frombuffer(bytes(b), dtype="<f2")[0])


def ref_q4k(blk):
    d, dmin = np.float32(_h(blk[0:2])), np.float32(_h(blk[2:4]))
    q = blk[4:16]

    def sm(j):
        if j < 4:
            return q[j] & 63, q[j + 4] & 63
        return (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)

    out = []
    for g in range(4):  # 64 elements per 32 qs bytes
        qs = blk[16 + 32 * g : 48 + 32 * g]
        for half in range(2):
            s, m = sm(2 * g + half)
            for l in range(32):
                v = (qs[l] & 15) if half == 0 else (qs[l] >> 4)
                out.append(np.float32(d * np.float32(s)) * np.float32(v) - np.float32(dmin * np.float32(m)))
    return out


def ref_q6k(blk):
    ql, qh, sc = blk[0:128], blk[128:192], np.frombuffer(bytes(blk[192:208]), dtype=np.int8)
    d = np.float32(_h(blk[208:210]))
    out = [0.0] * 256
    for h in range(2):
        for l in range(32):
            a, b = ql[64 * h + l], ql[64 * h + l + 32]
            c = qh[32 * h + l]
            qs = [(a & 15) | (((c >> 0) & 3) << 4), (b & 15) | (((c >> 2) & 3) << 4),
                  (a >> 4) | (((c >> 4) & 3) << 4), (b >> 4) | (((c >> 6) & 3) << 4)]
            for k in range(4):
                e = 128 * h + 32 * k + l
                out[e] = np.float32(d * np.float32(sc[8 * h + 2 * k + l // 16])) * np.float32(qs[k] - 32)
    return out


REF = {"Q4_K": ref_q4k, "Q6_K": ref_q6k}
DOFF = {"Q4_K": (0, 4), "Q6_K": (208, 210)}


def rand_blocks(kind, nb, seed=1):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (nb, KBB[kind]), dtype=np.uint8)
    for i in range(nb):
        for off in (DOFF[kind][0], DOFF[kind][0] + 2) if kind == "Q4_K" else (208,):
            raw[i, off : off + 2] = np.frombuffer(np.float16(rng.normal(0, 0.05)).tobytes(), dtype=np.uint8)
    return raw


def ref_all(kind, raw):
    return np.array([v for b in raw for v in REF[kind](bytes(b))], dtype=np.float32)


@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
def test_kquant_dequant_and_reads(tmp_path, kind):
    raw = rand_blocks(kind, 6)
    ref = ref_all(kind, raw)
    assert np.allclose(dequant_blocks(kind, raw[:3]), ref[:768], rtol=1e-6, atol=0)
    p = write(tmp_path, [("w", [512, 3], KCODE[kind], raw.reshape(-1))])
    r = next(read_gguf(p))
    v = ref.astype(np.float64)
    assert r["dtype"] == kind and r["shape"] == [3, 512]
    assert r["mean"] == pytest.approx(v.mean(), rel=1e-5, abs=1e-9)
    assert r["std"] == pytest.approx(v.std(), rel=1e-5)
    assert r["l2_norm"] == pytest.approx(np.sqrt((v * v).sum()), rel=1e-5)
    assert r["zero_fraction"] == pytest.approx((v == 0).mean())
    _, _, vals = next(iter(read_values(p)))
    rng = np.random.default_rng(3)
    idx = np.concatenate([rng.integers(0, 1536, 2000), [0, 1535, 255, 256, 511, 512]])
    assert np.allclose(vals.take(idx), ref[idx], rtol=1e-6, atol=0)
    assert vals.take(idx[:12].reshape(3, 4)).shape == (3, 4)
    assert vals.take([]).size == 0
    with pytest.raises(IndexError):
        vals.take([1536])
    chunks = list(vals.iter_chunks(elems=300))
    assert all(c.size % 256 == 0 for c in chunks[:-1])
    assert np.allclose(np.concatenate(chunks), ref, rtol=1e-6, atol=0)


@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
def test_kquant_lazy(tmp_path, monkeypatch, kind):
    nb = STATS_CHUNK // 256 * 2 + 5
    raw = rand_blocks(kind, nb, 5)
    p = write(tmp_path, [("w", [256, nb], KCODE[kind], raw.reshape(-1))])
    calls = []
    orig = gguf_quant.dequant_blocks
    monkeypatch.setattr(gguf_quant, "dequant_blocks", lambda dt, r: (calls.append(np.asarray(r).size), orig(dt, r))[1])
    r = next(read_gguf(p))
    assert r["shape"] == [nb, 256]
    assert calls and max(calls) <= STATS_CHUNK // 256 * KBB[kind]
    assert all(c % KBB[kind] == 0 for c in calls)


@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
def test_kquant_rejections(tmp_path, kind):
    raw = rand_blocks(kind, 2)
    for dims in ([300], [128, 2]):
        p = write(tmp_path, [("w", dims, KCODE[kind], raw.reshape(-1))])
        with pytest.raises(ValueError, match="multiple of 256"):
            next(read_gguf(p))
    p = write(tmp_path, [("w", [512], KCODE[kind], raw.reshape(-1))])
    p.write_bytes(p.read_bytes()[:-200])
    with pytest.raises(ValueError, match="past end"):
        next(read_gguf(p))
    data = build_gguf([("a", [4], F32, np.zeros(4, "<f4")), ("w", [256], KCODE[kind], raw[0])], align=16)
    (tmp_path / "al2.gguf").write_bytes(data)  # offset 16, but the file's alignment is 32
    with pytest.raises(ValueError, match="aligned"):
        list(read_gguf(tmp_path / "m.gguf"))


def test_big_tensor_is_lazy(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    rows, cols = 6000, 64
    nb = rows * cols // 32
    q = rng.integers(-128, 128, (nb, 32), dtype=np.int8)
    d = rng.normal(0, 0.05, nb).astype("<f2")
    raw = np.concatenate([d.view(np.uint8).reshape(nb, 2), q.view(np.uint8)], axis=1)
    ref = (d.astype(np.float32)[:, None] * q.astype(np.float32)).reshape(-1)
    assert ref.size > STATS_CHUNK
    p = write(tmp_path, [("w", [cols, rows], Q8_0, raw.reshape(-1))])
    calls = []
    orig = gguf_quant.dequant_blocks
    monkeypatch.setattr(gguf_quant, "dequant_blocks", lambda dt, r: (calls.append(np.asarray(r).size // 34), orig(dt, r))[1])
    shape, values = read_tensor(p, "w")
    pts, bad = sample_tensor(shape, values)
    expect, ebad = sample_tensor(shape, ref)
    assert pts == expect and bad == ebad == 0
    assert max(calls) <= STATS_CHUNK // 32 and max(calls) < nb
    assert sum(calls) < 2 * nb
    chunks = list(values.iter_chunks())
    assert all(c.size % 32 == 0 and c.size <= STATS_CHUNK for c in chunks)
    assert np.array_equal(np.concatenate(chunks), ref)


def test_nonfinite_scale(tmp_path):
    blk = bytes([0xFE, 0x7E]) + Q8_BLOCK[2:]
    p = write(tmp_path, [("a", [64], Q8_0, u8(Q8_BLOCK + blk))])
    _, _, v = next(iter(read_values(p)))
    assert count_nonfinite(v) == 32
    assert next(read_gguf(p))["nonfinite_count"] == 32


def test_server_mixed(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "mix.gguf").write_bytes(build_gguf([
        ("w32", [32, 2], F32, np.arange(64, dtype="<f4")), ("q8", [32], Q8_0, u8(Q8_BLOCK)),
        ("q4", [32], Q4_0, u8(Q4_BLOCK))]))
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    b = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, rows, _ = req(b + "/api/models/mix/tensors")
        assert st == 200
        by = {r["name"]: r for r in rows}
        assert by["q8"]["dtype"] == "Q8_0" and by["q4"]["dtype"] == "Q4_0"
        assert by["q8"]["mean"] == pytest.approx(Q8_REF.mean()) and by["q4"]["l2_norm"] == pytest.approx(np.linalg.norm(Q4_REF))
        st, sh, _ = req(b + "/api/models/mix/shape")
        assert st == 200 and "q8" in str(sh) and "q4" in str(sh)
        import urllib.request
        with urllib.request.urlopen(b + "/api/models/mix/render.png?tensor=q4") as r:
            assert r.read(4) == b"\x89PNG"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


# ---- K-quants: independent per-element reference decoders ----
Q4_K, Q6_K = 12, 14
KBB = {"Q4_K": 144, "Q6_K": 210}
KCODE = {"Q4_K": Q4_K, "Q6_K": Q6_K}


def _h(b):
    return float(np.frombuffer(bytes(b), dtype="<f2")[0])


def ref_q4k(blk):
    d, dmin = np.float32(_h(blk[0:2])), np.float32(_h(blk[2:4]))
    q = blk[4:16]

    def sm(j):
        if j < 4:
            return q[j] & 63, q[j + 4] & 63
        return (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)

    out = []
    for g in range(4):  # 64 elements per 32 qs bytes
        qs = blk[16 + 32 * g : 48 + 32 * g]
        for half in range(2):
            s, m = sm(2 * g + half)
            for l in range(32):
                v = (qs[l] & 15) if half == 0 else (qs[l] >> 4)
                out.append(np.float32(d * np.float32(s)) * np.float32(v) - np.float32(dmin * np.float32(m)))
    return out


def ref_q6k(blk):
    ql, qh, sc = blk[0:128], blk[128:192], np.frombuffer(bytes(blk[192:208]), dtype=np.int8)
    d = np.float32(_h(blk[208:210]))
    out = [0.0] * 256
    for h in range(2):
        for l in range(32):
            a, b = ql[64 * h + l], ql[64 * h + l + 32]
            c = qh[32 * h + l]
            qs = [(a & 15) | (((c >> 0) & 3) << 4), (b & 15) | (((c >> 2) & 3) << 4),
                  (a >> 4) | (((c >> 4) & 3) << 4), (b >> 4) | (((c >> 6) & 3) << 4)]
            for k in range(4):
                e = 128 * h + 32 * k + l
                out[e] = np.float32(d * np.float32(sc[8 * h + 2 * k + l // 16])) * np.float32(qs[k] - 32)
    return out


REF = {"Q4_K": ref_q4k, "Q6_K": ref_q6k}
DOFF = {"Q4_K": (0, 4), "Q6_K": (208, 210)}


def rand_blocks(kind, nb, seed=1):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (nb, KBB[kind]), dtype=np.uint8)
    for i in range(nb):
        for off in (DOFF[kind][0], DOFF[kind][0] + 2) if kind == "Q4_K" else (208,):
            raw[i, off : off + 2] = np.frombuffer(np.float16(rng.normal(0, 0.05)).tobytes(), dtype=np.uint8)
    return raw


def ref_all(kind, raw):
    return np.array([v for b in raw for v in REF[kind](bytes(b))], dtype=np.float32)


@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
def test_kquant_dequant_and_reads(tmp_path, kind):
    raw = rand_blocks(kind, 6)
    ref = ref_all(kind, raw)
    assert np.allclose(dequant_blocks(kind, raw[:3]), ref[:768], rtol=1e-6, atol=0)
    p = write(tmp_path, [("w", [512, 3], KCODE[kind], raw.reshape(-1))])
    r = next(read_gguf(p))
    v = ref.astype(np.float64)
    assert r["dtype"] == kind and r["shape"] == [3, 512]
    assert r["mean"] == pytest.approx(v.mean(), rel=1e-5, abs=1e-9)
    assert r["std"] == pytest.approx(v.std(), rel=1e-5)
    assert r["l2_norm"] == pytest.approx(np.sqrt((v * v).sum()), rel=1e-5)
    assert r["zero_fraction"] == pytest.approx((v == 0).mean())
    _, _, vals = next(iter(read_values(p)))
    rng = np.random.default_rng(3)
    idx = np.concatenate([rng.integers(0, 1536, 2000), [0, 1535, 255, 256, 511, 512]])
    assert np.allclose(vals.take(idx), ref[idx], rtol=1e-6, atol=0)
    assert vals.take(idx[:12].reshape(3, 4)).shape == (3, 4)
    assert vals.take([]).size == 0
    with pytest.raises(IndexError):
        vals.take([1536])
    chunks = list(vals.iter_chunks(elems=300))
    assert all(c.size % 256 == 0 for c in chunks[:-1])
    assert np.allclose(np.concatenate(chunks), ref, rtol=1e-6, atol=0)


@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
def test_kquant_lazy(tmp_path, monkeypatch, kind):
    nb = STATS_CHUNK // 256 * 2 + 5
    raw = rand_blocks(kind, nb, 5)
    p = write(tmp_path, [("w", [256, nb], KCODE[kind], raw.reshape(-1))])
    calls = []
    orig = gguf_quant.dequant_blocks
    monkeypatch.setattr(gguf_quant, "dequant_blocks", lambda dt, r: (calls.append(np.asarray(r).size), orig(dt, r))[1])
    r = next(read_gguf(p))
    assert r["shape"] == [nb, 256]
    assert calls and max(calls) <= STATS_CHUNK // 256 * KBB[kind]
    assert all(c % KBB[kind] == 0 for c in calls)


@pytest.mark.parametrize("kind", ["Q4_K", "Q6_K"])
def test_kquant_rejections(tmp_path, kind):
    raw = rand_blocks(kind, 2)
    for dims in ([300], [128, 2]):
        p = write(tmp_path, [("w", dims, KCODE[kind], raw.reshape(-1))])
        with pytest.raises(ValueError, match="multiple of 256"):
            next(read_gguf(p))
    p = write(tmp_path, [("w", [512], KCODE[kind], raw.reshape(-1))])
    p.write_bytes(p.read_bytes()[:-200])
    with pytest.raises(ValueError, match="past end"):
        next(read_gguf(p))
    data = build_gguf([("a", [4], F32, np.zeros(4, "<f4")), ("w", [256], KCODE[kind], raw[0])], align=16)
    (tmp_path / "al2.gguf").write_bytes(data)  # offset 16, but the file's alignment is 32
    with pytest.raises(ValueError, match="aligned"):
        next(read_gguf(tmp_path / "al2.gguf"))


def test_kquant_mixed_nonfinite(tmp_path):
    q4, q6 = rand_blocks("Q4_K", 2, 8), rand_blocks("Q6_K", 2, 9)
    q4[1, 0:2] = [0x00, 0x7C]  # inf d
    q6[1, 208:210] = [0x00, 0x7E]  # nan d
    bf = np.array([1, 2], dtype="<u2") + 0x3F80 * 0
    p = write(tmp_path, [("a", [256, 2], Q4_K, q4.reshape(-1)), ("b", [256, 2], Q6_K, q6.reshape(-1)),
                         ("c", [2], BF16, bf), ("d", [32], F32, np.ones(32, "<f4")), ("e", [32], Q8_0, u8(Q8_BLOCK))])
    rows = list(read_gguf(p))
    assert [r["dtype"] for r in rows] == ["Q4_K", "Q6_K", "BF16", "F32", "Q8_0"]
    for r, kind, raw in ((rows[0], "Q4_K", q4), (rows[1], "Q6_K", q6)):
        assert r["nonfinite_count"] == int((~np.isfinite(ref_all(kind, raw))).sum()) > 0


def test_server_kquant(tmp_path):
    import urllib.request
    q4, q6 = rand_blocks("Q4_K", 2, 11), rand_blocks("Q6_K", 2, 12)
    d = tmp_path / "m"
    d.mkdir()
    (d / "m.gguf").write_bytes(build_gguf([
        ("q4k", [256, 2], Q4_K, q4.reshape(-1)), ("q6k", [256, 2], Q6_K, q6.reshape(-1)),
        ("bf", [2], BF16, np.array([0x3F80, 0x4000], dtype="<u2"))]))
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    b = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, rows, _ = req(b + "/api/models/m/tensors")
        assert st == 200
        by = {r["name"]: r for r in rows}
        assert by["q4k"]["dtype"] == "Q4_K" and by["q6k"]["dtype"] == "Q6_K"
        assert by["q4k"]["mean"] == pytest.approx(ref_all("Q4_K", q4).astype(np.float64).mean(), rel=1e-4, abs=1e-9)
        assert by["q6k"]["mean"] == pytest.approx(ref_all("Q6_K", q6).astype(np.float64).mean(), rel=1e-4, abs=1e-9)
        for ep in ("shape", "fingerprint", "sculpture"):
            assert req(b + f"/api/models/m/{ep}")[0] == 200
        for tn in ("q4k", "q6k"):
            with urllib.request.urlopen(b + f"/api/models/m/render.png?tensor={tn}") as r:
                assert r.read(4) == b"\x89PNG"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def test_q4k_hand_block():
    SC = [1, 2, 3, 4, 37, 50, 45, 60]
    MN = [5, 6, 7, 8, 41, 22, 63, 34]
    blk = bytearray(144)
    blk[0:2] = np.float16(2.0).tobytes()
    blk[2:4] = np.float16(0.5).tobytes()
    for j in range(4):  # ggml get_scale_min_k4 layout
        blk[4 + j] = SC[j] | ((SC[j + 4] >> 4) << 6)
        blk[8 + j] = MN[j] | ((MN[j + 4] >> 4) << 6)
        blk[12 + j] = (SC[j + 4] & 15) | ((MN[j + 4] & 15) << 4)
    lo = [[(l + 3 * g) % 16 for l in range(32)] for g in range(4)]
    hi = [[(15 - l + 5 * g) % 16 for l in range(32)] for g in range(4)]
    for g in range(4):
        for l in range(32):
            blk[16 + 32 * g + l] = lo[g][l] | (hi[g][l] << 4)
    assert lo[0] != hi[0]
    exp = (
        [2.0 * 1 * q - 0.5 * 5 for q in lo[0]]
        + [2.0 * 2 * q - 0.5 * 6 for q in hi[0]]
        + [2.0 * 3 * q - 0.5 * 7 for q in lo[1]]
        + [2.0 * 4 * q - 0.5 * 8 for q in hi[1]]
        + [2.0 * 37 * q - 0.5 * 41 for q in lo[2]]
        + [2.0 * 50 * q - 0.5 * 22 for q in hi[2]]
        + [2.0 * 45 * q - 0.5 * 63 for q in lo[3]]
        + [2.0 * 60 * q - 0.5 * 34 for q in hi[3]]
    )
    out = dequant_blocks("Q4_K", np.frombuffer(bytes(blk), np.uint8))
    assert out.shape == (256,) and out.dtype == np.float32
    assert np.array_equal(out, np.array(exp, np.float32))
    assert out[0] == 2.0 * 1 * 0 - 2.5  # low nibble 0, sc 1, min 5
    assert out[1] == 2.0 * 1 * 1 - 2.5  # low nibble 1
    assert out[32] == 2.0 * 2 * 15 - 3.0  # high nibble 15, sc 2, min 6


def test_q6k_hand_block():
    SC = [3, -2, 5, -7, 1, -4, 6, -1, -3, 2, -5, 7, 4, -6, 1, -8]
    blk = bytearray(210)
    for i in range(128):
        blk[i] = (i * 7 + 3) % 256
    for i in range(64):
        blk[128 + i] = (i * 13 + 5) % 256
    blk[192:208] = np.array(SC, np.int8).tobytes()
    blk[208:210] = np.float16(0.5).tobytes()
    out = dequant_blocks("Q6_K", np.frombuffer(bytes(blk), np.uint8))
    assert out.shape == (256,) and out.dtype == np.float32
    # (index, hand-derived q, expected = 0.5 * scale * (q - 32)); covers both
    # halves, all four qh shifts and both l//16 scale choices.
    probes = [
        (0, 19, 0.5 * 3 * -13), (16, 19, 0.5 * -2 * -13),
        (32, 19, 0.5 * 5 * -13), (48, 19, 0.5 * -7 * -13),
        (64, 0, 0.5 * 1 * -32), (80, 23, 0.5 * -4 * -9),
        (96, 14, 0.5 * 6 * -18), (112, 53, 0.5 * -1 * 21),
        (128, 19, 0.5 * -3 * -13), (144, 19, 0.5 * 2 * -13),
        (160, 19, 0.5 * -5 * -13), (176, 19, 0.5 * 7 * -13),
        (192, 44, 0.5 * 4 * 12), (208, 51, 0.5 * -6 * 19),
        (224, 42, 0.5 * 1 * 10), (240, 17, 0.5 * -8 * -15),
    ]
    assert [p[2] for p in probes] == [
        -19.5, 13.0, -32.5, 45.5, -16.0, 18.0, -54.0, -10.5,
        19.5, -13.0, 32.5, -45.5, 24.0, -57.0, 5.0, 60.0,
    ]
    for i, _q, e in probes:
        assert out[i] == e, i
    q0 = [19, 42, 49, 8, 31, 38, 61, 4, 27, 34, 57, 0, 23, 46, 53, 12] * 2
    exp = [0.5 * 3 * (q - 32) for q in q0[:16]] + [0.5 * -2 * (q - 32) for q in q0[16:]]
    assert np.array_equal(out[:32], np.array(exp, np.float32))
