"""Sharded safetensors checkpoints: validated ``*.safetensors.index.json`` handling (stdlib only)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

INDEX_SUFFIX = ".safetensors.index.json"
MAX_INDEX_BYTES = 16 * 1024 * 1024


def is_index(path) -> bool:
    return Path(path).name.endswith(INDEX_SUFFIX)


def model_stem(path: Path) -> str:
    """Name minus the index suffix for an index file, else ``path.stem``."""
    return path.name[: -len(INDEX_SUFFIX)] if is_index(path) else path.stem


def _valid_shard_path(v: object) -> bool:
    """Lexical check: a relative '/'-separated .safetensors path with no '.', '..' or empty parts."""
    if not (isinstance(v, str) and v.endswith(".safetensors")):
        return False
    if any(c in v for c in ("\\", "\0", ":")) or v.startswith("/") or os.path.isabs(v):
        return False
    return all(part not in ("", ".", "..") for part in v.split("/"))


def _plain_basename(v: object) -> bool:
    return _valid_shard_path(v) and "/" not in v


def _load_weight_map(index: Path) -> dict:
    try:
        st = os.lstat(index)
    except OSError as exc:
        raise ValueError(f"cannot stat index: {exc}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError("index must be a regular file, not a symlink")
    if st.st_size > MAX_INDEX_BYTES:
        raise ValueError(f"index larger than {MAX_INDEX_BYTES} bytes")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(index, flags)
    with os.fdopen(fd, "rb") as f:
        data = f.read(MAX_INDEX_BYTES + 1)
    if len(data) > MAX_INDEX_BYTES:
        raise ValueError(f"index larger than {MAX_INDEX_BYTES} bytes")
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, MemoryError) as exc:
        raise ValueError("index is not valid JSON") from exc
    if not isinstance(doc, dict):
        raise ValueError("index JSON must be an object")
    wm = doc.get("weight_map")
    if not isinstance(wm, dict) or not wm:
        raise ValueError("index needs a non-empty weight_map object")
    return wm


_INDEX_CACHE: dict[tuple, dict[str, str]] = {}  # validated weight maps, treated as read-only
_INDEX_CACHE_MAX = 4


def _parse_index(index: Path) -> dict[str, str]:
    try:
        st = os.lstat(index)
        key = (str(index), st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        key = None
    if key is not None and key in _INDEX_CACHE:
        return _INDEX_CACHE[key]
    wm = _load_weight_map(index)
    for k, v in wm.items():
        if not isinstance(v, str):
            raise ValueError(f"weight_map value for {k!r} must be a string")
        if not _valid_shard_path(v):
            raise ValueError(f"weight_map value {v!r} is not a relative .safetensors path")
    if key is not None:
        while len(_INDEX_CACHE) >= _INDEX_CACHE_MAX:
            _INDEX_CACHE.pop(next(iter(_INDEX_CACHE)))
        _INDEX_CACHE[key] = wm
    return wm


def _check_shard(index_dir: Path, real_dir: str, rel: str) -> str | None:
    """None if the shard is safe and present, a message if absent; ValueError if unsafe."""
    parts = rel.split("/")
    cur = index_dir
    st = None
    for part in parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except (FileNotFoundError, NotADirectoryError):
            return f"shard {rel!r} missing"
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"shard {rel!r} must not use a symlink")
    if st is None or not stat.S_ISREG(st.st_mode):
        raise ValueError(f"shard {rel!r} must be a regular file")
    real = os.path.realpath(cur)
    if real != os.path.join(real_dir, *parts):
        raise ValueError(f"shard {rel!r} resolves outside the models directory")
    return None


def _classify(index: Path) -> tuple[dict[str, str], dict[str, str]]:
    """(weight_map, {missing shard rel path: message}). Unsafe shards raise ValueError."""
    index = Path(index)
    wm = _parse_index(index)
    real_dir = os.path.realpath(index.parent)
    missing: dict[str, str] = {}
    for v in sorted(set(wm.values())):
        msg = _check_shard(index.parent, real_dir, v)
        if msg:
            missing[v] = msg
    return wm, missing


def read_weight_map(index: Path) -> dict[str, str]:
    """Validated tensor name -> shard relative path (missing shards included). Raises ValueError/OSError."""
    return _classify(index)[0]


def missing_shards(index: Path) -> dict[str, str]:
    """Relative shard path -> message for shards the index names that are absent."""
    return _classify(index)[1]


def _plans(index: Path) -> tuple[list, list]:
    index = Path(index)
    wm, missing = _classify(index)
    groups: dict[str, set[str]] = {}
    for name, shard in wm.items():
        groups.setdefault(shard, set()).add(name)
    present = [(index.parent / s, frozenset(groups[s])) for s in sorted(groups) if s not in missing]
    gone = [(s, frozenset(groups[s])) for s in sorted(missing)]
    return present, gone


def shard_plan(index: Path) -> list[tuple[Path, frozenset[str]]]:
    """(shard path, tensor names) for present shards, sorted by relative path."""
    return _plans(index)[0]


def missing_plan(index: Path) -> list[tuple[str, frozenset[str]]]:
    """(relative path, tensor names) for missing shards, sorted by relative path."""
    return _plans(index)[1]


def referenced_names(index: Path) -> set[str]:
    """Plain shard file names a syntactically valid index names, even if validation fails."""
    try:
        wm = _load_weight_map(Path(index))
    except (ValueError, OSError):
        return set()
    return {v for v in wm.values() if _plain_basename(v)}


def referenced_paths(index: Path) -> set[str]:
    """Normalized paths of every shard a syntactically valid index names, plain names and subdirectory paths
    (``tensors/x.safetensors``) alike, even if validation fails. Purely lexical: nothing is resolved or read."""
    try:
        wm = _load_weight_map(Path(index))
    except (ValueError, OSError):
        return set()
    base = Path(index).parent
    return {os.path.normpath(base / v) for v in wm.values() if _valid_shard_path(v)}


def path_signature(path: Path) -> tuple:
    """Cache signature: (resolved path, mtime_ns, size) for the file, plus every shard for an index."""
    path = Path(path)
    paths = [path]
    extra: list = []
    if is_index(path):
        present, gone = _plans(path)
        paths += [s for s, _ in present]
        extra = [("missing", rel) for rel, _ in gone]
    out = []
    for p in paths:
        try:
            st = os.stat(p)
        except FileNotFoundError:
            if p == path:
                raise
            out.append((str(p), None, None))
            continue
        out.append((str(p.resolve()), st.st_mtime_ns, st.st_size))
    return tuple(out + extra)
