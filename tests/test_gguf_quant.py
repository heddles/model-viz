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


@pytest.mark.parametrize("dt", [12, 3, 99])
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
