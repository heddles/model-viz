"""Per-tensor fingerprint (layer, role, descriptors, profile) and a fixed-length vector."""

from __future__ import annotations

import math
import os
import re
from typing import Any

import numpy as np

from model_viz.readers import read_values

VERSION = 1
PROFILE_BINS = 32
ROLE_ORDER = ["embed", "norm", "attn_q", "attn_k", "attn_v", "attn_o", "ffn_gate", "ffn_up",
              "ffn_down", "output", "other"]
MAX_ELEMS = 1 << 22  # gather cap per tensor
MAX_SVD = 256  # the SVD runs on at most 256x256 sampled values
CHUNK = 1 << 18
BIG = 1e30

_LAYER = re.compile(r"(?:^|\.)(?:layers|blk|h|block)\.(\d+)\.")
_ROLES = [
    (("q_proj", "attn_q."), "attn_q"), (("k_proj", "attn_k."), "attn_k"), (("v_proj", "attn_v."), "attn_v"),
    (("o_proj", "attn_output", "attn_o."), "attn_o"), (("gate_proj", "ffn_gate"), "ffn_gate"),
    (("up_proj", "ffn_up"), "ffn_up"), (("down_proj", "ffn_down"), "ffn_down"),
]


def classify(name: str) -> tuple[int | None, str | None]:
    """(layer, role) from a HF or GGUF tensor name; null role (and layer) if unrecognised.

    "output" (lm_head/output.weight) is a deliberate extra role per GOAL.md.
    """
    m = _LAYER.search(name)
    layer = int(m.group(1)) if m else None
    rest = name[m.end():] if m else name
    for keys, role in _ROLES:
        if any(k in rest for k in keys):
            return layer, role
    if "norm" in rest:
        return layer, "norm"
    if layer is None:
        if rest.endswith(("embed_tokens.weight", "token_embd.weight")):
            return None, "embed"
        if rest in ("lm_head.weight", "output.weight"):
            return None, "output"
    return None, None


def _f(x: float) -> float:
    x = float(x)
    return 0.0 if not math.isfinite(x) else max(-BIG, min(BIG, x))


def _sample(shape: tuple[int, ...], values: Any) -> tuple[np.ndarray, int]:
    """Sampled values as a float32 (rows, cols) matrix (non-finite kept) and the true row count."""
    n = int(values.size) if hasattr(values, "size") else 0
    if not hasattr(values, "take"):
        values = np.asarray(values)
    if isinstance(values, np.ndarray):
        values = values.reshape(-1)  # a view for contiguous arrays; fancy indexing copies only idx
        gather = values.__getitem__
    else:
        gather = values.take
    if n == 0:
        return np.zeros((0, 0), np.float32), 0
    rows = shape[0] if len(shape) > 1 and shape[0] > 0 else 1
    cols = n // rows
    if rows * cols != n:
        rows, cols = 1, n
    if len(shape) <= 1 and n > MAX_ELEMS:
        ri = np.zeros(1, np.int64)
        ci = np.linspace(0, n - 1, MAX_ELEMS).round().astype(np.int64)
    elif n > MAX_ELEMS:
        ri = np.unique(np.linspace(0, rows - 1, max(1, MAX_ELEMS // cols)).round().astype(np.int64))
        ci = np.arange(cols, dtype=np.int64)
    else:
        ri = np.arange(rows, dtype=np.int64)
        ci = np.arange(cols, dtype=np.int64)
    out = np.empty((ri.size, ci.size), np.float32)
    step = max(1, CHUNK // max(ci.size, 1))
    for s in range(0, ri.size, step):
        r = ri[s:s + step]
        idx = (r[:, None] * cols + ci[None, :]).reshape(-1)
        v = np.asarray(gather(idx)).astype(np.float64)
        v = np.where(np.isfinite(v), np.clip(v, -BIG, BIG), np.nan)
        out[s:s + step] = v.reshape(r.size, ci.size)
    return out, rows


def _resample(v: np.ndarray, bins: int = PROFILE_BINS) -> list[float]:
    if v.size == 0:
        return [0.0] * bins
    if v.size >= bins:
        return [_f(c.mean()) for c in np.array_split(v, bins)]
    if v.size == 1:
        return [_f(v[0])] * bins
    return [_f(x) for x in np.interp(np.linspace(0, v.size - 1, bins), np.arange(v.size), v)]


def tensor_descriptors(shape: tuple[int, ...], values: Any) -> tuple[dict, list[float]]:
    """(descriptors, profile). Computed on a bounded sample (all values when small).
    spectral_decay is the share of spectral energy in the top 10% singular values of a
    sampled matrix of at most 256x256, so it is an approximation for large tensors."""
    two_d = len(shape) >= 2
    M, rows = _sample(shape, values)
    d = {"rms": 0.0, "kurtosis": 0.0, "outlier_fraction": 0.0, "spectral_decay": 0.0 if two_d else None}
    if M.size == 0:
        return d, [0.0] * PROFILE_BINS
    flat = M.reshape(-1)
    fin = np.isfinite(flat)
    cnt = int(fin.sum())
    if cnt:
        def chunks():
            for s in range(0, flat.size, CHUNK):
                c = flat[s:s + CHUNK].astype(np.float64)
                yield c[np.isfinite(c)]
        n = float(cnt)
        mean = sum(c.sum() for c in chunks()) / n
        ss = sum((c * c).sum() for c in chunks())
        rms = math.sqrt(ss / n)
        std = math.sqrt(sum(((c - mean) ** 2).sum() for c in chunks()) / n)
        d["rms"] = _f(rms)
        if std >= 1e-30:
            d["kurtosis"] = _f(sum((((c - mean) / std) ** 4).sum() for c in chunks()) / n - 3.0)
        if rms > 0:
            d["outlier_fraction"] = _f(sum((np.abs(c) > 6 * rms).sum() for c in chunks()) / n)
    if not fin.all():
        M = np.where(np.isfinite(M), M, 0.0).astype(np.float32)
    if two_d:
        sq = np.zeros(M.shape[1], np.float64)
        step = max(1, CHUNK // M.shape[1])
        for s in range(0, M.shape[0], step):
            b = M[s:s + step].astype(np.float64)
            sq += (b * b).sum(axis=0)
        norms = np.sqrt(sq * (rows / M.shape[0]))
        sub = M
        if sub.shape[0] > MAX_SVD:
            sub = sub[np.linspace(0, sub.shape[0] - 1, MAX_SVD).round().astype(np.int64)]
        if sub.shape[1] > MAX_SVD:
            sub = sub[:, np.linspace(0, sub.shape[1] - 1, MAX_SVD).round().astype(np.int64)]
        try:
            e = np.linalg.svd(sub.astype(np.float64), compute_uv=False) ** 2
            tot = float(e.sum())
            k = max(1, math.ceil(0.1 * e.size))
            d["spectral_decay"] = _f(e[:k].sum() / tot) if tot > 0 and math.isfinite(tot) else 0.0
        except (np.linalg.LinAlgError, ValueError):
            d["spectral_decay"] = 0.0
    else:
        norms = np.abs(M.reshape(-1).astype(np.float64))
    return d, _resample(norms)


def build_vector(tensors: list[dict]) -> list[float]:
    """99 numbers: 11 roles x 9, aggregated across layers, so the length never varies."""
    vec: list[float] = []
    for role in ROLE_ORDER:
        ts = [t for t in tensors if (t["role"] or "other") == role]
        if not ts:
            vec.extend([0.0] * 9)
            continue
        ds = [t["descriptors"] for t in ts]
        prof = np.mean([t["profile"] for t in ts], axis=0)
        vec.extend([
            1.0,
            float(np.mean([math.log10(1e-12 + x["rms"]) for x in ds])),
            float(np.mean([x["kurtosis"] for x in ds])),
            float(np.mean([x["outlier_fraction"] for x in ds])),
            float(np.mean([x["spectral_decay"] or 0.0 for x in ds])),
            math.log10(1e-12 + float(prof.mean())),
            math.log10(1e-12 + float(prof.max())),
            float(prof.std()),
            float(prof.argmax()) / (PROFILE_BINS - 1),
        ])
    return [_f(x) for x in np.nan_to_num(np.array(vec, dtype=np.float64))]


def fingerprint(path: str | os.PathLike[str]) -> dict[str, Any]:
    tensors = []
    for name, shape, values in read_values(path):
        layer, role = classify(name)
        d, prof = tensor_descriptors(tuple(shape), values)
        tensors.append({"name": name, "layer": layer, "role": role, "descriptors": d, "profile": prof})
    return {"version": VERSION, "vector": build_vector(tensors), "tensors": tensors}
