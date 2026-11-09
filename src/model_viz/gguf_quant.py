"""GGUF tensor types and lazy dequantization (F32, F16, BF16, Q8_0, Q4_0)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

STATS_CHUNK = 1 << 18  # elements per chunk (2 MiB of float64 per temporary)
BLOCK = 32
BLOCK_BYTES = {"Q8_0": 34, "Q4_0": 18}  # bytes per 32 elements
GGML_TYPES = {0: "F32", 1: "F16", 30: "BF16", 8: "Q8_0", 2: "Q4_0"}
ITEMSIZE = {"F32": 4, "F16": 2, "BF16": 2}


def nbytes(dtype: str, n: int) -> int:
    """Stored size of n elements; for quantized types n must be a multiple of 32."""
    if dtype in BLOCK_BYTES:
        return n // BLOCK * BLOCK_BYTES[dtype]
    return n * ITEMSIZE[dtype]


def dequant_blocks(dtype: str, raw: np.ndarray) -> np.ndarray:
    """raw: uint8 array of whole blocks (any shape ending in the block bytes
    when 2-D, or flat); returns float32 values, 32 per block."""
    bb = BLOCK_BYTES[dtype]
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1, bb)
    d = np.ascontiguousarray(raw[:, :2]).view("<f2").astype(np.float32)
    with np.errstate(all="ignore"):
        if dtype == "Q8_0":
            q = raw[:, 2:].view("i1").astype(np.float32)
        else:
            qs = raw[:, 2:]
            q = np.concatenate([qs & 0xF, qs >> 4], axis=1).astype(np.float32) - 8
        return (d * q).reshape(-1)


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

    def __len__(self) -> int:
        return self.size

    def _span(self, lo: int, hi: int) -> np.ndarray:
        """float32 values of elements [lo, hi); lo and hi are block aligned if quantized."""
        if self._quant:
            bb = BLOCK_BYTES[self._dt]
            return dequant_blocks(self._dt, self._mm[lo // BLOCK * bb : hi // BLOCK * bb])
        s = ITEMSIZE[self._dt]
        return _float_values(self._dt, np.asarray(self._mm[lo * s : hi * s]))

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
        blk, off = np.divmod(idx, BLOCK)
        ub, inv = np.unique(blk, return_inverse=True)
        bb = BLOCK_BYTES[self._dt]
        raw = np.asarray(self._mm).reshape(-1, bb)[ub]
        vals = dequant_blocks(self._dt, raw).reshape(len(ub), BLOCK)
        return vals[inv.reshape(idx.shape), off]

    def iter_chunks(self, elems: int = STATS_CHUNK) -> Iterator[np.ndarray]:
        step = max(BLOCK, elems // BLOCK * BLOCK) if self._quant else max(1, elems)
        for lo in range(0, self.size, step):
            yield self._span(lo, min(lo + step, self.size))

    def count_nonfinite(self) -> int:
        return sum(int((~np.isfinite(c)).sum()) for c in self.iter_chunks())

    def __array__(self, dtype=None, copy=None):
        parts = list(self.iter_chunks())
        out = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        return out if dtype is None else out.astype(dtype)
