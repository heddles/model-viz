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


def _plain_basename(v: object) -> bool:
    return (
        isinstance(v, str)
        and v not in ("", ".", "..")
        and v.endswith(".safetensors")
        and not any(c in v for c in ("/", "\\", "\0", ":"))
        and not os.path.isabs(v)
    )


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


def _parse_index(index: Path) -> dict[str, str]:
    wm = _load_weight_map(index)
    for k, v in wm.items():
        if not isinstance(v, str):
            raise ValueError(f"weight_map value for {k!r} must be a string")
        if not _plain_basename(v):
            raise ValueError(f"weight_map value {v!r} is not a plain .safetensors file name")
    return wm


def read_weight_map(index: Path) -> dict[str, str]:
    """Validated tensor name -> shard file name. Raises ValueError/OSError."""
    index = Path(index)
    wm = _parse_index(index)
    real_dir = os.path.realpath(index.parent)
    for v in set(wm.values()):
        shard = index.parent / v
        try:
            st = os.lstat(shard)
        except FileNotFoundError as exc:
            raise ValueError(f"shard {v!r} missing") from exc
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise ValueError(f"shard {v!r} must be a regular file, not a symlink")
        if os.path.dirname(os.path.realpath(shard)) != real_dir:
            raise ValueError(f"shard {v!r} resolves outside the models directory")
    return wm


def shard_plan(index: Path) -> list[tuple[Path, frozenset[str]]]:
    """(shard path, tensor names assigned to it), sorted by shard file name."""
    index = Path(index)
    groups: dict[str, set[str]] = {}
    for name, shard in read_weight_map(index).items():
        groups.setdefault(shard, set()).add(name)
    return [(index.parent / s, frozenset(groups[s])) for s in sorted(groups)]


def referenced_names(index: Path) -> set[str]:
    """Plain shard file names a syntactically valid index names, even if validation fails."""
    try:
        wm = _load_weight_map(Path(index))
    except (ValueError, OSError):
        return set()
    return {v for v in wm.values() if _plain_basename(v)}


def path_signature(path: Path) -> tuple:
    """Cache signature: (resolved path, mtime_ns, size) for the file, plus every shard for an index."""
    path = Path(path)
    paths = [path] + ([s for s, _ in shard_plan(path)] if is_index(path) else [])
    out = []
    for p in paths:
        st = os.stat(p)
        out.append((str(p.resolve()), st.st_mtime_ns, st.st_size))
    return tuple(out)
