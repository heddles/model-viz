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
from model_viz.sharded import is_index, missing_plan, missing_shards, read_weight_map, shard_plan

MAX_HEADER_BYTES = 100 * 1024 * 1024

# dtype name -> (bytes per element, numpy dtype used to decode; None for BF16)
_DTYPES: dict[str, tuple[int, str | None]] = {
    "F32": (4, "<f4"),
    "F16": (2, "<f2"),
    "BF16": (2, None),
    "I8": (1, "i1"),
    "U8": (1, "u1"),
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
    return dtype in _DTYPES or dtype == "NVFP4"


@dataclass(frozen=True)
class _Undecodable:
    """Storage placeholder for an undecodable item; ``msg`` empty = plain unsupported dtype."""

    msg: str = ""


def _item_ok(item) -> bool:
    """Decodable as listed: an NVFP4 group, or a plain decodable dtype (bare U8 is not)."""
    if item.error:
        return False
    return bool(item.parts) or (item.dtype != "U8" and is_decodable(item.dtype))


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


@dataclass(frozen=True, slots=True)
class _Ent:
    """One tensor of one safetensors file, header only."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int
    shard: Path
    base: int


@dataclass(frozen=True, slots=True)
class _Item:
    """One listed tensor; ``parts`` is (packed, scale, global) names for NVFP4
    and (codes, scale) names for MXFP8."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    parts: tuple[str, ...] = ()
    invert: bool = False
    error: str = ""


def _entries(path, allow: frozenset[str] | None = None) -> list[_Ent]:
    path = Path(path)
    with path.open("rb") as f:
        entries = _parse_header(f, os.fstat(f.fileno()).st_size)
        base = f.tell()
    _check_allow(entries, allow)
    return [
        _Ent(n, d, tuple(sh), s, e, path, base)
        for n, d, sh, s, e in entries
        if allow is None or n in allow
    ]


def _all_entries(path, wanted: frozenset[str] | None = None) -> list[_Ent]:
    """Entries of the file, or of every shard of an index (in shard_plan order).
    With ``wanted``, only shards holding such a name are read, and only those names kept."""
    if not is_index(path):
        return [e for e in _entries(path) if wanted is None or e.name in wanted]
    out: list[_Ent] = []
    for shard, names in shard_plan(Path(path)):
        if wanted is not None and not (names & wanted):
            continue
        ents = _entries(shard, names)
        out.extend(e for e in ents if wanted is None or e.name in wanted)
    return out


def _is_scalar(shape: tuple[int, ...]) -> bool:
    return math.prod(shape) == 1 and len(shape) <= 1


def _group(rows: list[tuple[str, str, tuple[int, ...]]]) -> list[_Item]:
    """Fold NVFP4 weights and their scale tensors into one ``<m>.weight`` item."""
    by = {n: (d, sh) for n, d, sh in rows}
    grouped: dict[str, _Item] = {}
    dropped: set[str] = set()

    def fits(w: tuple[int, ...], scale_name: str, glob_name: str) -> bool:
        sc, gl = by.get(scale_name), by.get(glob_name)
        if len(w) != 2 or sc is None or gl is None:
            return False
        cols = w[1] * 2
        return (
            cols % 16 == 0
            and sc[0] == "F8_E4M3"
            and sc[1] == (w[0], cols // 16)
            and gl[0] == "F32"
            and _is_scalar(gl[1])
        )

    for name, dtype, shape in rows:
        if dtype != "U8":
            continue
        if name.endswith(".weight_packed"):
            m, invert, gname = name[: -len(".weight_packed")], True, "weight_global_scale"
        elif name.endswith(".weight"):
            m, invert, gname = name[: -len(".weight")], False, "weight_scale_2"
        else:
            continue
        if not fits(shape, f"{m}.weight_scale", f"{m}.{gname}"):
            continue
        grouped[name] = _Item(
            f"{m}.weight", "NVFP4", (shape[0], shape[1] * 2),
            (name, f"{m}.weight_scale", f"{m}.{gname}"), invert,
        )
        dropped.update(grouped[name].parts[1:])
    for name, dtype, shape in rows:
        if dtype != "F8_E4M3" or name in grouped:
            continue
        cands = [f"{name}_scale", f"{name}.scale"]
        if name.endswith(".weight"):
            cands.insert(0, f"{name[: -len('.weight')]}.weight_scale")
        sname = next((c for c in cands if c in by and by[c][0] == "U8"), None)
        if len(shape) != 2 or sname is None:
            continue
        sc = by[sname]
        if shape[1] % 32 == 0 and sc[1] == (shape[0], shape[1] // 32):
            grouped[name] = _Item(name, "MXFP8", shape, (name, sname))
        else:
            if shape[1] % 32 == 0:
                exp = f"expected {[shape[0], shape[1] // 32]}"
            else:
                exp = f"expected [{shape[0]}, cols/32] with cols % 32 == 0 (weight shape {list(shape)})"
            grouped[name] = _Item(
                name, "F8_E4M3", shape, (), False,
                f"MXFP8 scale shape mismatch: {sname!r} is {list(sc[1])}, {exp}",
            )
        dropped.add(sname)
    out: list[_Item] = []
    for name, dtype, shape in rows:
        if name in grouped:
            out.append(grouped[name])
        elif name not in dropped:
            out.append(_Item(name, dtype, shape))
    return out


def _grouped_headers(path) -> list[_Item]:
    return _group([(e.name, e.dtype, e.shape) for e in _all_entries(path)])


def _map_ent(e: _Ent) -> np.ndarray:
    itemsize, np_dtype = _DTYPES[e.dtype]
    np_dtype = np_dtype or "<u2"
    n = (e.end - e.start) // itemsize
    if n == 0:
        return np.empty(0, dtype=np_dtype)
    try:
        return np.memmap(e.shard, dtype=np_dtype, mode="r", offset=e.base + e.start, shape=(n,))
    except (ValueError, OSError) as exc:
        raise ValueError(f"tensor {e.name!r}: truncated data") from exc


def _build(item: _Item, ents: dict[str, _Ent]):
    if item.dtype == "MXFP8":
        w, sc = (ents[p] for p in item.parts)
        return Mxfp8Values(_map_ent(w), _map_ent(sc), item.shape[0], item.shape[1])
    if item.dtype == "U8":
        raise ValueError(f"tensor {item.name!r}: unsupported dtype 'U8'")
    if not item.parts:
        return _map_ent(ents[item.name])
    packed, scale, glob = (ents[p] for p in item.parts)
    g = float(np.asarray(_map_ent(glob), dtype="<f4").reshape(-1)[0])
    with np.errstate(all="ignore"):
        factor = float(np.float64(1.0) / np.float64(g)) if item.invert else g
    return Nvfp4Values(_map_ent(packed), _map_ent(scale), factor, item.shape[0], item.shape[1])


def _mapped_any(path, only: str | None = None, undecodable: bool = False):
    """Yield (name, dtype, shape, storage) in file order; storage is a read-only memmap
    (uint16 for BF16), Nvfp4Values or Mxfp8Values (``only`` ending in .weight also fetches
    its .weight_scale). With ``only``, other tensors are never mapped."""
    wanted = None
    if only is not None:
        names = {only}
        if only.endswith(".weight"):
            m = only[: -len(".weight")]
            names |= {f"{m}.weight_packed", f"{m}.weight_scale", f"{m}.weight_global_scale",
                      f"{m}.weight_scale_2"}
        names |= {f"{only}_scale", f"{only}.scale"}
        wanted = frozenset(names)
    ents = _all_entries(path, wanted)
    by = {e.name: e for e in ents}
    for item in _group([(e.name, e.dtype, e.shape) for e in ents]):
        if only is not None and item.name != only:
            continue
        if not _item_ok(item):
            if undecodable:
                yield item.name, item.dtype, item.shape, _Undecodable(item.error)
            continue
        yield item.name, item.dtype, item.shape, _build(item, by)


def read_safetensors(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    """Yield per-tensor statistics in file order, holding one tensor at a time.

    Raises ValueError for malformed or unsafe files.
    """
    for name, dtype, shape, st in _mapped_any(path, undecodable=True):
        if isinstance(st, _Undecodable):
            yield {"name": name, "dtype": dtype, "shape": list(shape),
                   "error": st.msg or f"unsupported dtype {dtype!r}"}
        elif isinstance(st, (Nvfp4Values, Mxfp8Values)):
            yield _stats_chunks(name, dtype, shape, st.size, st.iter_chunks)
        else:
            yield _stats_array(name, dtype, shape, st)
    if is_index(path):
        for rel, names in missing_plan(Path(path)):
            for name in sorted(names):
                yield {"name": name, "dtype": None, "shape": None, "error": f"shard {rel!r} missing"}


def safetensors_tensor_count(path: str | os.PathLike[str]) -> int:
    """Count tensors from the header only; reads no tensor data. Raises ValueError/OSError."""
    n = len(_grouped_headers(path))
    if is_index(path):
        n += sum(len(names) for _r, names in missing_plan(Path(path)))
    return n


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
        if isinstance(st, (Nvfp4Values, Mxfp8Values)):
            yield shape, _kurtosis_chunks(st.iter_chunks)
            continue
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


_FP4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0.0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float64)


class Nvfp4Values:
    """Lazily dequantized NVFP4 weight: FP4 * E4M3 group scale * factor, decoded by row groups."""

    dtype = np.dtype(np.float32)

    def __init__(self, packed: np.ndarray, scale: np.ndarray, factor: float, rows: int, cols: int):
        self._p = packed.reshape(rows, cols // 2)
        self._s = scale.reshape(rows, cols // 16)
        self._f = factor
        self.rows, self.cols = rows, cols
        self.size = rows * cols
        self.shape = (self.size,)

    def __len__(self) -> int:
        return self.size

    def _rows(self, r0: int, r1: int) -> np.ndarray:
        b = np.asarray(self._p[r0:r1])
        out = np.empty((r1 - r0, self.cols), dtype=np.float64)
        out[:, 0::2] = _FP4[b & 15]
        out[:, 1::2] = _FP4[b >> 4]
        with np.errstate(all="ignore"):
            out *= np.repeat(_FP8_TABLES["F8_E4M3"][np.asarray(self._s[r0:r1])], 16, axis=1)
            out *= self._f
        return out

    def iter_chunks(self) -> Iterator[np.ndarray]:
        """float64 chunks, whole rows at a time (one chunk when size <= STATS_CHUNK)."""
        if self.size == 0:
            return
        step = max(1, STATS_CHUNK // self.cols)
        for r in range(0, self.rows, step):
            yield self._rows(r, min(r + step, self.rows)).reshape(-1)

    def take(self, idx) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        r, c = np.divmod(idx, self.cols)
        byte = np.asarray(self._p[r, c >> 1])
        nib = np.where(c & 1, byte >> 4, byte & 15)
        with np.errstate(all="ignore"):
            v = _FP4[nib] * _FP8_TABLES["F8_E4M3"][np.asarray(self._s[r, c >> 4])] * self._f
        return v.astype(np.float32)

    def read_span(self, lo: int, hi: int) -> np.ndarray:
        lo, hi = max(0, lo), min(self.size, hi)
        if hi <= lo:
            return np.empty(0, dtype=np.float32)
        r0, r1 = lo // self.cols, (hi - 1) // self.cols + 1
        flat = self._rows(r0, r1).reshape(-1)
        return flat[lo - r0 * self.cols : hi - r0 * self.cols].astype(np.float32)

    def count_nonfinite(self) -> int:
        return sum(int((~np.isfinite(c)).sum()) for c in self.iter_chunks())

    def __array__(self, dtype=None, copy=None):
        out = np.empty(self.size, dtype=np.float32)
        step = max(1, STATS_CHUNK // max(self.cols, 1))
        for r in range(0, self.rows, step):
            r1 = min(r + step, self.rows)
            out[r * self.cols : r1 * self.cols] = self._rows(r, r1).reshape(-1)
        return out if dtype is None else out.astype(dtype)


_E8M0 = 2.0 ** (np.arange(256) - 127.0)
_E8M0[255] = np.nan


class Mxfp8Values(Nvfp4Values):
    """Lazily dequantized MXFP8 weight: E4M3 * 2**(s-127) per 32-column group (255 = NaN).

    Shares the row-chunked API of Nvfp4Values (isinstance checks there cover it)."""

    def __init__(self, codes: np.ndarray, scale: np.ndarray, rows: int, cols: int):
        self._c = codes.reshape(rows, cols)
        self._s = scale.reshape(rows, cols // 32)
        self.rows, self.cols = rows, cols
        self.size = rows * cols
        self.shape = (self.size,)

    def _rows(self, r0: int, r1: int) -> np.ndarray:
        out = _FP8_TABLES["F8_E4M3"][np.asarray(self._c[r0:r1])].astype(np.float64)
        with np.errstate(all="ignore"):
            out *= np.repeat(_E8M0[np.asarray(self._s[r0:r1])], 32, axis=1)
        return out

    def take(self, idx) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        r, c = np.divmod(idx, self.cols)
        with np.errstate(all="ignore"):
            v = _FP8_TABLES["F8_E4M3"][np.asarray(self._c[r, c])] * _E8M0[np.asarray(self._s[r, c >> 5])]
        return v.astype(np.float32)


def count_nonfinite(values: Any) -> int:
    """NaN + ±inf count over the whole tensor, scanned in STATS_CHUNK chunks."""
    if isinstance(values, Bf16Values):
        return values.count_nonfinite()
    if isinstance(values, (GgufValues, Nvfp4Values, Mxfp8Values)):
        return values.count_nonfinite()
    bad = 0
    if not isinstance(values, np.ndarray) and not hasattr(values, "__array__"):
        return 0  # opaque gather-only object: cannot be scanned without extra gathers
    flat = np.asarray(values).reshape(-1)
    for i in range(0, int(flat.size), STATS_CHUNK):
        bad += int((~np.isfinite(flat[i : i + STATS_CHUNK].astype(np.float64))).sum())
    return bad


def _lazy_values(dtype: str, storage: np.ndarray):
    if isinstance(storage, (Nvfp4Values, Mxfp8Values)):
        return storage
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
        if shard is not None and shard in missing_shards(Path(path)):
            raise ValueError(f"shard {shard!r} missing")
    gen = _mapped_any(path, only=name)
    for _, dtype, shape, st in gen:
        return shape, _lazy_values(dtype, st)
    bad = _undecodable_item(path, name)
    if bad is not None:
        if bad.error:
            raise UnsupportedDtype(f"tensor {name!r}: {bad.error}")
        raise UnsupportedDtype(f"tensor {name!r} has unsupported dtype {bad.dtype!r}")
    return None


def _undecodable_item(path, name: str):
    if Path(path).suffix == ".gguf":
        return None
    for item in _grouped_headers(path):
        if item.name == name and not _item_ok(item):
            return item
    return None


def gguf_tensor_count(path: str | os.PathLike[str]) -> int:
    """Count tensors from the header only. Raises ValueError/OSError."""
    with Path(path).open("rb") as f:
        return len(_parse_gguf(f, os.fstat(f.fileno()).st_size)[0])


def tensor_names(path: str | os.PathLike[str]) -> list[str]:
    """Tensor names in file order, from the header only. Raises ValueError/OSError."""
    names = [h[0] for h in tensor_headers(path)]
    if is_index(path):
        for _rel, miss in missing_plan(Path(path)):
            names.extend(sorted(miss))
    return names


def tensor_headers(
    path: str | os.PathLike[str], decodable_only: bool = False
) -> list[tuple[str, str, tuple[int, ...]]]:
    """(name, dtype, shape) in file order, from the header only. Raises ValueError/OSError."""
    if Path(path).suffix == ".gguf":
        with Path(path).open("rb") as f:
            return [(e[0], e[1], tuple(e[2])) for e in _parse_gguf(f, os.fstat(f.fileno()).st_size)[0]]
    return [
        (i.name, i.dtype, i.shape)
        for i in _grouped_headers(path)
        if not decodable_only or _item_ok(i)
    ]


_GGUF_STRUCT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_GGUF_META_STR = 512  # longer string values are skipped, not stored


def gguf_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Scalar key/value metadata (ints, floats, bools, short strings) of a GGUF header.

    Arrays and long strings are skipped. Bounded by the same limits as the tensor parser.
    Raises ValueError/OSError."""
    out: dict[str, Any] = {}
    with Path(path).open("rb") as f:
        b = _GgufBuf(f, os.fstat(f.fileno()).st_size)
        if b.take(4) != b"GGUF":
            raise ValueError("bad GGUF magic")
        if b.u32() not in (2, 3):
            raise ValueError("unsupported GGUF version")
        b.u64()  # tensor count
        kv_count = b.u64()
        if kv_count > GGUF_MAX_COUNT or kv_count > b.remaining():
            raise ValueError("GGUF metadata count is implausible")
        for _ in range(kv_count):
            key = b.string()
            vtype = b.u32()
            if vtype in _GGUF_STRUCT:
                fmt = _GGUF_STRUCT[vtype]
                out[key] = struct.unpack(fmt, b.take(struct.calcsize(fmt)))[0]
            elif vtype == 8:
                n = b.u64()
                if n <= _GGUF_META_STR:
                    out[key] = b.take(n).decode("utf-8", "replace")
                else:
                    b.skip(n)
            else:
                _gguf_skip_value(b, vtype, 0)
    return out
