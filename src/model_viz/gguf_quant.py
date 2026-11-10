"""GGUF tensor types and lazy dequantization (F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q6_K)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

STATS_CHUNK = 1 << 18  # elements per chunk (2 MiB of float64 per temporary)
QK_K = 256
BLOCK_BYTES = {"Q8_0": 34, "Q4_0": 18, "Q4_K": 144, "Q6_K": 210}  # bytes per block
BLOCK_ELEMS = {"Q8_0": 32, "Q4_0": 32, "Q4_K": QK_K, "Q6_K": QK_K}  # elements per block
GGML_TYPES = {0: "F32", 1: "F16", 30: "BF16", 8: "Q8_0", 2: "Q4_0", 12: "Q4_K", 14: "Q6_K"}
ITEMSIZE = {"F32": 4, "F16": 2, "BF16": 2}


def nbytes(dtype: str, n: int) -> int:
    """Stored size of n elements; for quantized types n must be a multiple of the block size."""
    if dtype in BLOCK_BYTES:
        return n // BLOCK_ELEMS[dtype] * BLOCK_BYTES[dtype]
    return n * ITEMSIZE[dtype]


def _f16(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x).view("<f2").astype(np.float32).reshape(-1)


def _deq_32(dtype: str, raw: np.ndarray) -> np.ndarray:
    d = _f16(raw[:, :2])
    if dtype == "Q8_0":
        q = raw[:, 2:].view("i1").astype(np.float32)
    else:
        qs = raw[:, 2:]
        q = np.concatenate([qs & 0xF, qs >> 4], axis=1).astype(np.float32) - 8
    return (d[:, None] * q).reshape(-1)


def _deq_q4k(raw: np.ndarray) -> np.ndarray:
    n = raw.shape[0]
    d, dmin = _f16(raw[:, 0:2]), _f16(raw[:, 2:4])
    s = raw[:, 4:16].reshape(n, 3, 4)
    a, b, c = s[:, 0], s[:, 1], s[:, 2]
    sc = np.concatenate([a & 63, (c & 15) | ((a >> 2) & 48)], axis=1).astype(np.float32)
    mn = np.concatenate([b & 63, (c >> 4) | ((b >> 2) & 48)], axis=1).astype(np.float32)
    shifts = np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)
    q = ((raw[:, 16:].reshape(n, 4, 1, 32) >> shifts) & 15).reshape(n, 8, 32).astype(np.float32)
    out = (d[:, None] * sc)[:, :, None] * q - (dmin[:, None] * mn)[:, :, None]
    return out.reshape(-1)


def _deq_q6k(raw: np.ndarray) -> np.ndarray:
    n = raw.shape[0]
    ql = raw[:, :128].reshape(n, 2, 1, 2, 32)  # half, -, 32-group (l / l+32), l
    qh = raw[:, 128:192].reshape(n, 2, 1, 32)
    scales = raw[:, 192:208].view("i1").astype(np.float32)
    d = _f16(raw[:, 208:210])
    lo = np.stack([ql[:, :, 0, 0] & 15, ql[:, :, 0, 1] & 15, ql[:, :, 0, 0] >> 4, ql[:, :, 0, 1] >> 4], axis=2)
    hi = np.stack([(qh[:, :, 0] >> sh) & 3 for sh in (0, 2, 4, 6)], axis=2)  # (n,2,4,32)
    q = (lo.astype(np.int16) | (hi.astype(np.int16) << 4)) - 32  # element = half*128 + k*32 + l
    out = (d[:, None] * scales)[:, :, None] * q.reshape(n, 16, 16).astype(np.float32)
    return out.reshape(-1)


def dequant_blocks(dtype: str, raw: np.ndarray) -> np.ndarray:
    """raw: uint8 array of whole blocks (flat or 2-D); returns flat float32
    values, BLOCK_ELEMS[dtype] per block."""
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1, BLOCK_BYTES[dtype])
    with np.errstate(all="ignore"):
        if dtype == "Q4_K":
            return _deq_q4k(raw)
        if dtype == "Q6_K":
            return _deq_q6k(raw)
        return _deq_32(dtype, raw)


def _float_values(dtype: str, raw: np.ndarray) -> np.ndarray:
    if dtype == "F32":
        return raw.view("<f4").astype(np.float32)
    if dtype == "F16":
        return raw.view("<f2").astype(np.float32)
    return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)


class GgufValues:
    """Lazy flat float32 values of one GGUF tensor over a uint8 buffer (memmap)."""

    dtype = np.dtype(np.float32)

    def __init__(self, dtype: str, mm: np.ndarray, n: int):
        self._dt = dtype
        self._mm = mm
        self.size = int(n)
        self.shape = (self.size,)
        self._quant = dtype in BLOCK_BYTES
        self._be = BLOCK_ELEMS.get(dtype, 1)

    def __len__(self) -> int:
        return self.size

    def _span(self, lo: int, hi: int) -> np.ndarray:
        """float32 values of elements [lo, hi); lo and hi are block aligned if quantized."""
        if self._quant:
            bb = BLOCK_BYTES[self._dt]
            return dequant_blocks(self._dt, self._mm[lo // self._be * bb : hi // self._be * bb])
        s = ITEMSIZE[self._dt]
        return _float_values(self._dt, np.asarray(self._mm[lo * s : hi * s]))

    def read_span(self, lo: int, hi: int) -> np.ndarray:
        """float32 values of elements [lo, hi), any bounds: one contiguous read."""
        lo, hi = max(0, int(lo)), min(self.size, int(hi))
        if hi <= lo:
            return np.zeros(0, dtype=np.float32)
        if not self._quant:
            return self._span(lo, hi)
        be = self._be
        a = lo // be * be
        b = min(self.size, -(-hi // be) * be)
        return self._span(a, b)[lo - a : hi - a]

    def take(self, idx) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == 0:
            return np.zeros(idx.shape, dtype=np.float32)
        if int(idx.min()) < 0 or int(idx.max()) >= self.size:
            raise IndexError("index out of range for GGUF tensor")
        if not self._quant:
            s = ITEMSIZE[self._dt]
            flat = idx.reshape(-1)
            byte_idx = (flat[:, None] * s + np.arange(s)).reshape(-1)
            raw = np.asarray(self._mm[byte_idx]).reshape(-1, s)
            return _float_values(self._dt, np.ascontiguousarray(raw)).reshape(idx.shape)
        blk, off = np.divmod(idx, self._be)
        ub, inv = np.unique(blk, return_inverse=True)
        bb = BLOCK_BYTES[self._dt]
        raw = np.asarray(self._mm).reshape(-1, bb)[ub]
        vals = dequant_blocks(self._dt, raw).reshape(len(ub), self._be)
        return vals[inv.reshape(idx.shape), off]

    def iter_chunks(self, elems: int = STATS_CHUNK) -> Iterator[np.ndarray]:
        be = self._be
        step = max(be, elems // be * be) if self._quant else max(1, elems)
        for lo in range(0, self.size, step):
            yield self._span(lo, min(lo + step, self.size))

    def count_nonfinite(self) -> int:
        return sum(int((~np.isfinite(c)).sum()) for c in self.iter_chunks())

    def __array__(self, dtype=None, copy=None):
        parts = list(self.iter_chunks())
        out = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        return out if dtype is None else out.astype(dtype)
