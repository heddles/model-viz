"""Streaming readers for untrusted model files (safetensors only; never pickle)."""

from __future__ import annotations

import json
import math
import os
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MAX_HEADER_BYTES = 100 * 1024 * 1024

# dtype name -> (bytes per element, numpy dtype used to decode; None for BF16)
_DTYPES: dict[str, tuple[int, str | None]] = {
    "F32": (4, "<f4"),
    "F16": (2, "<f2"),
    "BF16": (2, None),
    "I8": (1, "i1"),
}


@dataclass(frozen=True, slots=True)
class TensorStats:
    """Per-tensor statistics, computed in float64.

    ``std`` is the population standard deviation (ddof=0). ``l2_norm`` is
    sqrt(sum(x**2)); ``zero_fraction`` is zero elements / element count.
    """

    name: str
    dtype: str
    shape: tuple[int, ...]
    mean: float
    std: float
    l2_norm: float
    zero_fraction: float

    def to_dict(self) -> dict[str, object]:
        """JSON-friendly form (shape as a list)."""
        return {
            "name": self.name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "mean": self.mean,
            "std": self.std,
            "l2_norm": self.l2_norm,
            "zero_fraction": self.zero_fraction,
        }


def _decode(raw: bytes, dtype: str) -> np.ndarray:
    _, np_dtype = _DTYPES[dtype]
    if np_dtype is None:  # BF16 is the top 16 bits of a float32
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return bits.view(np.float32)
    return np.frombuffer(raw, dtype=np_dtype)


def _parse_header(f, file_size: int) -> list[tuple[str, str, tuple[int, ...], int, int]]:
    prefix = f.read(8)
    if len(prefix) != 8:
        raise ValueError("safetensors file too short to contain a header length")
    (header_len,) = struct.unpack("<Q", prefix)
    if header_len > MAX_HEADER_BYTES:
        raise ValueError(f"header length {header_len} exceeds limit {MAX_HEADER_BYTES}")
    if 8 + header_len > file_size:
        raise ValueError("header length exceeds file size")
    try:
        header = json.loads(f.read(header_len).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"header is not valid JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("header JSON must be an object")

    data_size = file_size - 8 - header_len
    entries = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"tensor {name!r}: entry must be an object")
        dtype = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in _DTYPES:
            raise ValueError(f"tensor {name!r}: unsupported dtype {dtype!r}")
        if (
            not isinstance(shape, list)
            or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape)
        ):
            raise ValueError(f"tensor {name!r}: invalid shape")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(o, int) and not isinstance(o, bool) for o in offsets)
        ):
            raise ValueError(f"tensor {name!r}: invalid data_offsets")
        start, end = offsets
        if start < 0 or end < start or end > data_size:
            raise ValueError(f"tensor {name!r}: data_offsets {offsets} outside file data")
        expected = math.prod(shape) * _DTYPES[dtype][0]
        if end - start != expected:
            raise ValueError(
                f"tensor {name!r}: data size {end - start} does not match shape/dtype ({expected})"
            )
        entries.append((name, dtype, tuple(shape), start, end))

    entries.sort(key=lambda e: (e[3], e[4]))
    prev_end = 0
    for name, _, _, start, end in entries:
        if start < prev_end and end > start:
            raise ValueError(f"tensor {name!r}: data_offsets overlap another tensor")
        prev_end = max(prev_end, end)
    return entries


def read_safetensors(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    """Yield per-tensor statistics in file order, holding one tensor at a time.

    Raises ValueError for malformed or unsafe files.
    """
    with Path(path).open("rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        entries = _parse_header(f, file_size)
        base = f.tell()
        for name, dtype, shape, start, end in entries:
            f.seek(base + start)
            raw = f.read(end - start)
            if len(raw) != end - start:
                raise ValueError(f"tensor {name!r}: truncated data")
            values = _decode(raw, dtype).astype(np.float64)
            del raw
            n = values.size
            if n == 0:
                mean = std = norm = zero = 0.0
            else:
                mean = float(values.mean())
                std = float(values.std())
                norm = float(np.sqrt(np.sum(values * values)))
                zero = float(np.count_nonzero(values == 0) / n)
            del values
            yield TensorStats(name, dtype, shape, mean, std, norm, zero).to_dict()


def safetensors_tensor_count(path: str | os.PathLike[str]) -> int:
    """Count tensors from the header only; reads no tensor data. Raises ValueError/OSError."""
    with Path(path).open("rb") as f:
        return len(_parse_header(f, os.fstat(f.fileno()).st_size))
