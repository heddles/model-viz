"""Display names for models, read from the config next to the checkpoint.

A model's name comes from ``config.yaml`` and ``config.json`` in its directory. Both are read when both exist,
and for each field the first file in that order that has it wins; the fields, in priority order, are
``name``, ``model_name``, ``_name_or_path`` (its last path part), ``architectures[0]`` and ``model_type``.
With none of them (or no config) there is no display name and callers fall back to the model's id.

A config describes one model, so it only names a checkpoint that is alone in its directory: a directory
of several unrelated top-level models would otherwise give them all the same name.
Config files are untrusted input: size-capped, never executed, and symlinks are ignored."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

MAX_CONFIG_BYTES = 1 << 20
MAX_NAME_CHARS = 100
NAME_FIELDS = ("name", "model_name", "_name_or_path")
CONFIG_FILES = ("config.yaml", "config.json")  # read in this order; the first with a field wins


def _read_text(path: Path) -> str | None:
    try:
        st = os.lstat(path)
        if not (st.st_mode & 0o170000) == 0o100000 or st.st_size > MAX_CONFIG_BYTES:  # regular files only
            return None
        with open(path, "rb") as f:
            return f.read(MAX_CONFIG_BYTES + 1).decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _scalar(v: str) -> str:
    v = v.strip()
    if v[:1] in ("\"", "'"):
        end = v.find(v[0], 1)
        if end > 0:
            return v[1:end]
    return re.split(r"\s+#", v, maxsplit=1)[0].strip()


def parse_simple_yaml(text: str) -> dict:
    """The top-level scalars and flat lists of a YAML file; nested mappings and anything fancier are ignored.

    Enough for ``name: Qwen2.5-3B`` or ``architectures: [A]`` / ``architectures:\\n  - A``."""
    out: dict = {}
    key = None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#") or line.startswith(("---", "...")):
            continue
        if line[0] in " \t":
            s = line.strip()
            if key is not None and s.startswith("- ") and isinstance(out.get(key), list):
                out[key].append(_scalar(s[2:]))
            continue
        k, sep, v = line.partition(":")
        if not sep or not k.strip() or " " in k.strip():
            key = None
            continue
        key, v = _scalar(k), v.strip()
        if v.startswith("[") and v.endswith("]"):
            out[key] = [_scalar(x) for x in v[1:-1].split(",") if x.strip()]
        elif v == "":
            out[key] = []  # a block list if indented "- " lines follow; stays [] for a nested mapping
        else:
            out[key] = _scalar(v)
    return out


def _docs(directory: Path) -> list[dict]:
    docs = []
    for fn in CONFIG_FILES:
        text = _read_text(directory / fn)
        if text is None:
            continue
        try:
            doc = json.loads(text) if fn.endswith(".json") else parse_simple_yaml(text)
        except (ValueError, RecursionError):
            continue
        if isinstance(doc, dict):
            docs.append(doc)
    return docs


def clean_name(v: object) -> str | None:
    """A short single-line printable string, or None."""
    if not isinstance(v, str):
        return None
    s = " ".join("".join(c for c in v if c.isprintable() or c.isspace()).split())
    return s[:MAX_NAME_CHARS].rstrip() or None


def _last_part(v: object) -> str | None:
    if not isinstance(v, str):
        return None
    part = v.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    return None if part in ("", ".", "..") else part


def name_from_docs(docs: list[dict]) -> str | None:
    for field in NAME_FIELDS:
        for d in docs:
            v = d.get(field)
            n = clean_name(_last_part(v) if field == "_name_or_path" else v)
            if n:
                return n
    for d in docs:
        a = d.get("architectures")
        n = clean_name(a[0]) if isinstance(a, list) and a else None
        if n:
            return n
    for d in docs:
        n = clean_name(d.get("model_type"))
        if n:
            return n
    return None


def config_name(directory: Path) -> str | None:
    """The display name configured in ``directory`` (see the module doc), or None."""
    return name_from_docs(_docs(Path(directory)))


def names_for_ids(ids: dict[str, Path]) -> dict[str, str]:
    """id -> display name, for every id: the config name when the model is alone in its directory,
    else the id itself (``dir~stem`` shows as ``dir/stem``)."""
    alone: dict[Path, int] = {}
    for p in ids.values():
        alone[p.parent] = alone.get(p.parent, 0) + 1
    out: dict[str, str] = {}
    for mid, p in ids.items():
        n = config_name(p.parent) if alone[p.parent] == 1 else None
        out[mid] = n or mid.replace("~", "/")
    return out
