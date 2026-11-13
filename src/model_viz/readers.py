"""Streaming readers for untrusted model files (safetensors and GGUF; never pickle)."""

from __future__ import annotations

import json
import math
import os
import struct
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from model_viz import gguf_quant
from model_viz.gguf_quant import STATS_CHUNK, GgufValues
from model_viz.sharded import is_index, read_weight_map, shard_plan

MAX_HEADER_BYTES = 100 * 1024 * 1024

# dtype name -> (bytes per element, numpy dtype used to decode; None for BF16)
_DTYPES: dict[str, tuple[int, str | None]] = {
    "F32": (4, "<f4"),
    "F16": (2, "<f2"),
    "BF16": (2, None),
    "I8": (1, "i1"),
    "F8_E4M3": (1, "u1"),
    "F8_E5M2": (1, "u1"),
}


def _fp8_table(exp_bits: int, man_bits: int, bias: int, ieee_special: bool) -> np.ndarray:
    """float64 value of each of the 256 FP8 codes."""
    out = np.empty(256, dtype=np.float64)
    for c in range(256):
        e = (c >> man_bits) & ((1 << exp_bits) - 1)
        m = c & ((1 << man_bits) - 1)
        if e == 0:
            v = m * 2.0 ** (1 - bias - man_bits)
        elif ieee_special and e == (1 << exp_bits) - 1:
            v = math.inf if m == 0 else math.nan
        elif not ieee_special and e == (1 << exp_bits) - 1 and m == (1 << man_bits) - 1:
            v = math.nan
        else:
            v = (1 + m / (1 << man_bits)) * 2.0 ** (e - bias)
        out[c] = -v if c >> 7 else v
    return out


_FP8_TABLES = {"F8_E4M3": _fp8_table(4, 3, 7, False), "F8_E5M2": _fp8_table(5, 2, 15, True)}


@dataclass(frozen=True, slots=True)
class TensorStats:
    """Per-tensor statistics, computed in float64.

    ``std`` is the population standard deviation (ddof=0). ``l2_norm`` is
    sqrt(sum(x**2)); ``zero_fraction`` is zero elements / total element count
    (non-finite values stay in the denominator). mean, std and l2_norm cover
    finite values only (NaN if none are finite; the server emits null).
    ``nonfinite_count`` is the NaN plus +-inf count.
    """

    name: str
    dtype: str
    shape: tuple[int, ...]
    mean: float
    std: float
    l2_norm: float
    zero_fraction: float
    nonfinite_count: int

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
            "nonfinite_count": self.nonfinite_count,
        }


def _storage(raw: bytes, dtype: str) -> np.ndarray:
    """1-D view of the stored elements without conversion (BF16 stays uint16)."""
    _, np_dtype = _DTYPES[dtype]
    return np.frombuffer(raw, dtype=np_dtype or "<u2")


def _to_f64(chunk: np.ndarray, dtype: str) -> np.ndarray:
    """float64 values of one chunk of storage."""
    if dtype == "BF16":
        return (chunk.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    if dtype in _FP8_TABLES:
        return _FP8_TABLES[dtype][chunk]
    return chunk.astype(np.float64)


def _stats_array(name: str, dtype: str, shape: tuple[int, ...], storage: np.ndarray) -> dict[str, Any]:
    """Statistics of a storage array (see _stats_chunks for the numerics)."""
    n = int(storage.size)

    def chunks() -> Iterator[np.ndarray]:
        for i in range(0, n, STATS_CHUNK):
            yield _to_f64(storage[i : i + STATS_CHUNK], dtype)

    return _stats_chunks(name, dtype, shape, n, chunks)


def _stats_chunks(
    name: str, dtype: str, shape: tuple[int, ...], n: int, chunks: Callable[[], Iterator[np.ndarray]]
) -> dict[str, Any]:
    """Statistics from a factory of float64 chunks (each <= STATS_CHUNK elements, n in
    total). Tensors above STATS_CHUNK elements are computed chunk-wise in two passes
    (the factory is called twice), so results may differ from a one-shot computation
    in the last digits; smaller ones use the one-shot formulas."""
    bad = 0
    if n == 0:
        mean = std = norm = zero = 0.0
    elif n <= STATS_CHUNK:
        values = next(chunks())
        fin = np.isfinite(values)
        k = int(fin.sum())
        bad = n - k
        f = values if k == n else values[fin]
        if k == 0:
            mean = std = norm = math.nan
        else:
            mean = float(f.mean())
            std = float(f.std())
            norm = float(np.sqrt(np.sum(f * f)))
        zero = float(np.count_nonzero(values == 0) / n)
    else:
        total = sumsq = 0.0
        zeros = k = 0
        for c in chunks():
            cf = c[np.isfinite(c)]
            k += int(cf.size)
            total += float(cf.sum())
            sumsq += float(np.dot(cf, cf))
            zeros += int(np.count_nonzero(c == 0))
        bad = n - k
        zero = zeros / n
        if k == 0:
            mean = std = norm = math.nan
        else:
            m = total / k
            m2 = 0.0
            for c in chunks():
                cf = c[np.isfinite(c)]
                m2 += float(np.square(cf - m).sum())
            mean, std = m, math.sqrt(m2 / k)
            norm = math.sqrt(sumsq)
    return TensorStats(name, dtype, shape, mean, std, norm, zero, bad).to_dict()


class UnsupportedDtype(ValueError):
    """A valid tensor whose dtype this viewer cannot decode."""


def is_decodable(dtype: str) -> bool:
    return dtype in _DTYPES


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
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, MemoryError) as exc:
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
        if not isinstance(dtype, str):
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
        expected = math.prod(shape) * _DTYPES[dtype][0] if dtype in _DTYPES else None
        if expected is not None and end - start != expected:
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


def _check_allow(entries, allow: frozenset[str] | None) -> None:
    if allow is None:
        return
    missing = allow - {e[0] for e in entries}
    if missing:
        raise ValueError(f"tensor {sorted(missing)[0]!r} listed in index is missing from shard")


def _mapped_any(path, only: str | None = None, undecodable: bool = False):
    if is_index(path):
        for shard, names in shard_plan(Path(path)):
            if only is not None and only not in names:
                continue
            yield from _mapped_safetensors(shard, only=only, allow=names, undecodable=undecodable)
    else:
        yield from _mapped_safetensors(path, only=only, undecodable=undecodable)


def _mapped_safetensors(
    path: str | os.PathLike[str],
    only: str | None = None,
    allow: frozenset[str] | None = None,
    undecodable: bool = False,
) -> Iterator[tuple[str, str, tuple[int, ...], np.ndarray]]:
    """Yield (name, dtype, shape, storage) in file order; storage is a read-only
    1-D memmap (uint16 for BF16). With ``only``, other tensors are never mapped."""
    with Path(path).open("rb") as f:
        file_size = os.fstat(f.fileno()).st_size
        entries = _parse_header(f, file_size)
        base = f.tell()
    _check_allow(entries, allow)
    for name, dtype, shape, start, end in entries:
        if only is not None and name != only:
            continue
        if allow is not None and name not in allow:
            continue
        if not is_decodable(dtype):
            if undecodable:
                yield name, dtype, shape, None
            continue
        itemsize, np_dtype = _DTYPES[dtype]
        np_dtype = np_dtype or "<u2"
        n = (end - start) // itemsize
        if n == 0:
            yield name, dtype, shape, np.empty(0, dtype=np_dtype)
            continue
        try:
            mm = np.memmap(path, dtype=np_dtype, mode="r", offset=base + start, shape=(n,))
        except (ValueError, OSError) as exc:
            raise ValueError(f"tensor {name!r}: truncated data") from exc
        yield name, dtype, shape, mm


def read_safetensors(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    """Yield per-tensor statistics in file order, holding one tensor at a time.

    Raises ValueError for malformed or unsafe files.
    """
    for name, dtype, shape, st in _mapped_any(path, undecodable=True):
        if st is None:
            yield {"name": name, "dtype": dtype, "shape": list(shape), "error": f"unsupported dtype {dtype!r}"}
        else:
            yield _stats_array(name, dtype, shape, st)


def safetensors_tensor_count(path: str | os.PathLike[str]) -> int:
    """Count tensors from the header only; reads no tensor data. Raises ValueError/OSError."""
    if is_index(path):
        return len(tensor_names(path))
    with Path(path).open("rb") as f:
        return len(_parse_header(f, os.fstat(f.fileno()).st_size))


GGUF_MAX_COUNT = 1 << 20  # tensors / metadata KVs / array items
GGUF_MAX_STR = 1 << 20
GGUF_MAX_DIMS = 4
_GGUF_MAX_ELEMS = 1 << 40
_GGUF_DTYPES = gguf_quant.GGML_TYPES
# scalar KV value type -> struct format / width
_GGUF_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class _GgufBuf:
    def __init__(self, f, size: int):
        self.f = f
        self.size = size

    def remaining(self) -> int:
        return self.size - self.f.tell()

    def take(self, n: int) -> bytes:
        if n < 0 or n > self.remaining():
            raise ValueError("GGUF file truncated or length exceeds file size")
        data = self.f.read(n)
        if len(data) != n:
            raise ValueError("GGUF file truncated")
        return data

    def skip(self, n: int) -> None:
        if n < 0 or n > self.remaining():
            raise ValueError("GGUF file truncated or length exceeds file size")
        self.f.seek(n, os.SEEK_CUR)

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > GGUF_MAX_STR:
            raise ValueError(f"GGUF string length {n} exceeds limit")
        try:
            return self.take(n).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("GGUF string is not valid UTF-8") from exc


def _gguf_skip_value(b: _GgufBuf, vtype: int, depth: int) -> None:
    if vtype in _GGUF_SCALAR:
        b.skip(_GGUF_SCALAR[vtype])
    elif vtype == 8:
        b.string()
    elif vtype == 9:
        if depth >= 1:
            raise ValueError("GGUF nested arrays are not supported")
        et = b.u32()
        n = b.u64()
        if n > GGUF_MAX_COUNT:
            raise ValueError(f"GGUF array length {n} exceeds limit")
        if et in _GGUF_SCALAR:
            b.skip(n * _GGUF_SCALAR[et])
        elif et in (8, 9):
            for _ in range(n):
                _gguf_skip_value(b, et, depth + 1)
        else:
            raise ValueError(f"unknown GGUF value type {et}")
    else:
        raise ValueError(f"unknown GGUF value type {vtype}")


def _parse_gguf(f, size: int):
    """Return (entries, data_base); entries are (name, dtype, shape, offset, nbytes) in file order."""
    b = _GgufBuf(f, size)
    if b.take(4) != b"GGUF":
        raise ValueError("bad GGUF magic")
    version = b.u32()
    if version not in (2, 3):
        raise ValueError(f"unsupported GGUF version {version}")
    tensor_count = b.u64()
    kv_count = b.u64()
    for what, c in (("tensor", tensor_count), ("metadata", kv_count)):
        if c > GGUF_MAX_COUNT or c > b.remaining():
            raise ValueError(f"GGUF {what} count {c} is implausible")
    align = 32
    for _ in range(kv_count):
        key = b.string()
        vtype = b.u32()
        if key == "general.alignment":
            if vtype not in (4, 10):
                raise ValueError("general.alignment must be u32 or u64")
            align = b.u32() if vtype == 4 else b.u64()
            if align <= 0 or align & (align - 1):
                raise ValueError("general.alignment must be a positive power of 2")
        else:
            _gguf_skip_value(b, vtype, 0)
    infos = []
    for _ in range(tensor_count):
        name = b.string()
        n_dims = b.u32()
        if not 1 <= n_dims <= GGUF_MAX_DIMS:
            raise ValueError(f"tensor {name!r}: n_dims {n_dims} out of range")
        dims = [b.u64() for _ in range(n_dims)]
        dt = b.u32()
        offset = b.u64()
        if dt not in _GGUF_DTYPES:
            raise ValueError(f"unsupported GGUF dtype {dt}")
        infos.append((name, _GGUF_DTYPES[dt], dims, offset))
    data_base = -(-b.f.tell() // align) * align
    if data_base > size:
        raise ValueError("GGUF data section starts past end of file")
    entries = []
    for name, dtype, dims, offset in infos:
        elems = 1
        for d in dims:
            elems *= d
            if elems > _GGUF_MAX_ELEMS:
                raise ValueError(f"tensor {name!r}: element count too large")
        be = gguf_quant.BLOCK_ELEMS.get(dtype)
        if be and dims[0] % be:
            raise ValueError(f"tensor {name!r}: {dtype} row length not a multiple of {be}")
        nbytes = gguf_quant.nbytes(dtype, elems)
        if offset % gguf_quant.ITEMSIZE.get(dtype, 1):
            raise ValueError(f"tensor {name!r}: offset {offset} misaligned for {dtype}")
        if offset % align:
            raise ValueError(f"tensor {name!r}: offset {offset} not aligned to {align}")
        if data_base + offset + nbytes > size:
            raise ValueError(f"tensor {name!r}: data extends past end of file")
        # GGUF dims are innermost-first; reverse to row-major (numpy-style) order.
        entries.append((name, dtype, tuple(reversed(dims)), offset, nbytes))
    prev_end = 0
    for name, _, _, off, nb in sorted(entries, key=lambda e: (e[3], e[4])):
        if off < prev_end and nb > 0:
            raise ValueError(f"tensor {name!r}: data overlaps another tensor")
        prev_end = max(prev_end, off + nb)
    return entries, data_base


def _mapped_gguf(
    path: str | os.PathLike[str], only: str | None = None
) -> Iterator[tuple[str, str, tuple[int, ...], GgufValues]]:
    """Yield (name, dtype, shape, values) in file order, one tensor at a time;
    values is lazy over a read-only memmap. With ``only``, other tensors are never mapped."""
    with Path(path).open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        entries, base = _parse_gguf(f, size)
    for name, dtype, shape, off, nb in entries:
        if only is not None and name != only:
            continue
        if nb == 0:
            mm = np.empty(0, dtype=np.uint8)
        else:
            try:
                mm = np.memmap(path, dtype=np.uint8, mode="r", offset=base + off, shape=(nb,))
            except (ValueError, OSError) as exc:
                raise ValueError(f"tensor {name!r}: truncated data") from exc
        yield name, dtype, shape, GgufValues(dtype, mm, math.prod(shape))
        del mm


def read_gguf(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    """Yield per-tensor statistics in file order, one tensor at a time.

    Same dict as read_safetensors, with ``dtype`` the stored name (F32, F16, BF16,
    Q8_0, Q4_0) and statistics of the dequantized values, computed chunk-wise.
    Shapes are reversed from GGUF's innermost-first order into row-major order.
    Any other ggml type (K-quants included) and any malformed file raises ValueError.
    """
    for name, dtype, shape, values in _mapped_gguf(path):
        yield _stats_chunks(
            name, dtype, shape, values.size,
            lambda v=values: (c.astype(np.float64) for c in v.iter_chunks()),
        )


def _kurtosis_chunks(chunks: Callable[[], Iterator[np.ndarray]]) -> float:
    """Pearson kurtosis m4/m2**2 (normal = 3) of the finite values; two streamed passes.
    NaN if fewer than 4 finite values or zero variance."""
    k = 0
    total = 0.0
    for c in chunks():
        cf = c[np.isfinite(c)]
        k += int(cf.size)
        total += float(cf.sum())
    if k < 4:
        return math.nan
    m = total / k
    m2 = m4 = 0.0
    for c in chunks():
        d = c[np.isfinite(c)] - m
        d2 = np.square(d)
        m2 += float(d2.sum())
        m4 += float(np.dot(d2, d2))
    if m2 == 0 or not math.isfinite(m2) or not math.isfinite(m4):
        return math.nan
    return (m4 / k) / (m2 / k) ** 2


def read_kurtosis(path: str | os.PathLike[str]) -> Iterator[tuple[tuple[int, ...], float]]:
    """Yield (shape, kurtosis) per tensor in file order, one tensor at a time."""
    if Path(path).suffix == ".gguf":
        for _name, _dtype, shape, values in _mapped_gguf(path):
            yield shape, _kurtosis_chunks(lambda v=values: (c.astype(np.float64) for c in v.iter_chunks()))
        return
    for _name, dtype, shape, st in _mapped_any(path):
        n = int(st.size)

        def chunks(st=st, n=n, dtype=dtype) -> Iterator[np.ndarray]:
            for i in range(0, n, STATS_CHUNK):
                yield _to_f64(st[i : i + STATS_CHUNK], dtype)

        yield shape, _kurtosis_chunks(chunks)


class Bf16Values:
    """Lazily decoded BF16 or FP8 storage: gathers decode only the requested elements."""

    dtype = np.dtype(np.float32)

    def __init__(self, storage: np.ndarray, dtype: str = "BF16"):
        self._st = storage
        self._dt = dtype
        self.size = int(storage.size)
        self.shape = (self.size,)

    def __len__(self) -> int:
        return self.size

    def take(self, idx) -> np.ndarray:
        if self._dt in _FP8_TABLES:
            return _FP8_TABLES[self._dt][np.asarray(self._st.take(idx))].astype(np.float32)
        bits = np.asarray(self._st.take(idx)).astype(np.uint32) << 16
        return bits.view(np.float32)

    def read_span(self, lo: int, hi: int) -> np.ndarray:
        """float32 values of elements [lo, hi): one contiguous read."""
        st = np.asarray(self._st[max(0, lo) : max(0, hi)])
        if self._dt in _FP8_TABLES:
            return _FP8_TABLES[self._dt][st].astype(np.float32)
        return (st.astype(np.uint32) << 16).view(np.float32)

    def count_nonfinite(self) -> int:
        bad = 0
        for i in range(0, self.size, STATS_CHUNK):
            bad += int((~np.isfinite(_to_f64(np.asarray(self._st[i : i + STATS_CHUNK]), self._dt))).sum())
        return bad

    def __array__(self, dtype=None, copy=None):
        if self._dt in _FP8_TABLES:
            out = _FP8_TABLES[self._dt][np.asarray(self._st)].astype(np.float32)
        else:
            out = (np.asarray(self._st).astype(np.uint32) << 16).view(np.float32)
        return out if dtype is None else out.astype(dtype)


def count_nonfinite(values: Any) -> int:
    """NaN + ±inf count over the whole tensor, scanned in STATS_CHUNK chunks."""
    if isinstance(values, Bf16Values):
        return values.count_nonfinite()
    if isinstance(values, GgufValues):
        return values.count_nonfinite()
    bad = 0
    if not isinstance(values, np.ndarray) and not hasattr(values, "__array__"):
        return 0  # opaque gather-only object: cannot be scanned without extra gathers
    flat = np.asarray(values).reshape(-1)
    for i in range(0, int(flat.size), STATS_CHUNK):
        bad += int((~np.isfinite(flat[i : i + STATS_CHUNK].astype(np.float64))).sum())
    return bad


def _lazy_values(dtype: str, storage: np.ndarray):
    return Bf16Values(storage, dtype) if dtype == "BF16" or dtype in _FP8_TABLES else storage


def read_values(path: str | os.PathLike[str]) -> Iterator[tuple[str, tuple[int, ...], Any]]:
    """Yield (name, shape, values) in file order, one tensor at a time.

    Values are lazy (memmap, Bf16Values or GgufValues); all support .size and .take.
    """
    if Path(path).suffix == ".gguf":
        for name, _, shape, values in _mapped_gguf(path):
            yield name, shape, values
    else:
        for name, dtype, shape, st in _mapped_any(path):
            yield name, shape, _lazy_values(dtype, st)


def read_tensor(path: str | os.PathLike[str], name: str) -> tuple[tuple[int, ...], Any] | None:
    """Return (shape, values) of one named tensor, or None if absent."""
    if Path(path).suffix == ".gguf":
        for _, _, shape, values in _mapped_gguf(path, only=name):
            return shape, values
        return None
    if is_index(path):
        shard = read_weight_map(Path(path)).get(name)
        if shard is None:
            return None
        gen = _mapped_safetensors(Path(path).parent / shard, only=name, allow=frozenset([name]))
    else:
        gen = _mapped_safetensors(path, only=name)
    for _, dtype, shape, st in gen:
        return shape, _lazy_values(dtype, st)
    bad = _undecodable_dtype(path, name)
    if bad is not None:
        raise UnsupportedDtype(f"tensor {name!r} has unsupported dtype {bad!r}")
    return None


def _undecodable_dtype(path, name: str) -> str | None:
    if Path(path).suffix == ".gguf":
        return None
    if is_index(path):
        shard = read_weight_map(Path(path)).get(name)
        if shard is None:
            return None
        path = Path(path).parent / shard
    with Path(path).open("rb") as f:
        entries = _parse_header(f, os.fstat(f.fileno()).st_size)
    for n, dtype, *_ in entries:
        if n == name and not is_decodable(dtype):
            return dtype
    return None


def gguf_tensor_count(path: str | os.PathLike[str]) -> int:
    """Count tensors from the header only. Raises ValueError/OSError."""
    with Path(path).open("rb") as f:
        return len(_parse_gguf(f, os.fstat(f.fileno()).st_size)[0])


def tensor_names(path: str | os.PathLike[str]) -> list[str]:
    """Tensor names in file order, from the header only. Raises ValueError/OSError."""
    if is_index(path):
        out: list[str] = []
        for shard, names in shard_plan(Path(path)):
            with shard.open("rb") as f:
                entries = _parse_header(f, os.fstat(f.fileno()).st_size)
            _check_allow(entries, names)
            out.extend(e[0] for e in entries if e[0] in names)
        return out
    with Path(path).open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        if Path(path).suffix == ".gguf":
            return [e[0] for e in _parse_gguf(f, size)[0]]
        return [e[0] for e in _parse_header(f, size)]


def tensor_headers(
    path: str | os.PathLike[str], decodable_only: bool = False
) -> list[tuple[str, str, tuple[int, ...]]]:
    """(name, dtype, shape) in file order, from the header only. Raises ValueError/OSError."""
    if is_index(path):
        out: list[tuple[str, str, tuple[int, ...]]] = []
        for shard, names in shard_plan(Path(path)):
            with shard.open("rb") as f:
                entries = _parse_header(f, os.fstat(f.fileno()).st_size)
            _check_allow(entries, names)
            out.extend((e[0], e[1], tuple(e[2])) for e in entries if e[0] in names and (not decodable_only or is_decodable(e[1])))
        return out
    with Path(path).open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        if Path(path).suffix == ".gguf":
            return [(e[0], e[1], tuple(e[2])) for e in _parse_gguf(f, size)[0]]
        return [
            (e[0], e[1], tuple(e[2]))
            for e in _parse_header(f, size)
            if not decodable_only or is_decodable(e[1])
        ]
