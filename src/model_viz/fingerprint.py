"""Per-tensor descriptors and a fixed-length model fingerprint vector (numpy only)."""

from __future__ import annotations

import functools
import math
import re
from typing import Any

import numpy as np

from model_viz.gguf_quant import STATS_CHUNK
from model_viz.readers import read_values

FINGERPRINT_VERSION = 1
ROLES = ("embed", "norm", "attn_q", "attn_k", "attn_v", "attn_o",
         "ffn_gate", "ffn_up", "ffn_down", "output", "other")
PROFILE_BINS = 32
CHUNK = STATS_CHUNK
SVD_CAP = 256
EPS = 1e-8

_LAYER_RES = (re.compile(r"(?:^|\.)layers\.(\d{1,6})\."), re.compile(r"^blk\.(\d{1,6})\."))


@functools.lru_cache(maxsize=256)
def _token_re(tokens: tuple[str, ...]) -> "re.Pattern[str]":
    return re.compile(r"(?:^|[._])(?:" + "|".join(re.escape(t) for t in tokens) + r")(?:[._]|$)")


def _has(name: str, *tokens: str) -> bool:
    return _token_re(tokens).search(name) is not None


def layer_of(name: str) -> int | None:
    """Layer number of a tensor name (same rule as ``classify(name)[0]``, but cheap)."""
    for rx in _LAYER_RES:
        m = rx.search(name)
        if m:
            return int(m.group(1))
    return None


def classify(name: str) -> tuple[int | None, str]:
    layer = None
    rest = name
    for rx in _LAYER_RES:
        m = rx.search(name)
        if m:
            layer = int(m.group(1))
            rest = name[m.end():]
            break
    base = re.sub(r"\.(weight|bias)$", "", rest)
    if _has(base, "ffn_gate_inp"):
        return layer, "other"
    if "norm" in base:
        return layer, "norm"
    if _has(base, "embed_tokens", "token_embd"):
        return None, "embed"
    for role, toks in (("attn_q", ("q_proj", "attn_q")), ("attn_k", ("k_proj", "attn_k")),
                       ("attn_v", ("v_proj", "attn_v")), ("attn_o", ("o_proj", "attn_output")),
                       ("ffn_gate", ("gate_proj", "ffn_gate")), ("ffn_up", ("up_proj", "ffn_up")),
                       ("ffn_down", ("down_proj", "ffn_down"))):
        if _has(base, *toks):
            return layer, role
    if _has(base, "lm_head") or base == "output":
        return None, "output"
    return layer, "other"


def _safe(x: float, default: float = 0.0) -> float:
    x = float(x)
    return float(np.clip(x, -1e30, 1e30)) if math.isfinite(x) else default


def _gather(values: Any, idx: np.ndarray) -> Any:
    # ndarray.take copies the whole (memmapped) array; fancy indexing copies only idx.
    return values.reshape(-1)[idx] if isinstance(values, np.ndarray) else values.take(idx)


def _read(values: Any, lo: int, hi: int) -> np.ndarray:
    if isinstance(values, np.ndarray):
        raw = values.reshape(-1)[lo:hi]
    elif hasattr(values, "read_span"):
        raw = values.read_span(lo, hi)
    else:
        raw = _gather(values, np.arange(lo, hi))
    x = np.asarray(raw, dtype=np.float64)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def _resample(cn: np.ndarray) -> list[float]:
    k = len(cn)
    if k == 0:
        return [0.0] * PROFILE_BINS
    if k < PROFILE_BINS:
        return [float(cn[(b * k) // PROFILE_BINS]) for b in range(PROFILE_BINS)]
    bins = (np.arange(k) * PROFILE_BINS) // k
    sums = np.bincount(bins, weights=cn, minlength=PROFILE_BINS)
    cnt = np.bincount(bins, minlength=PROFILE_BINS)
    return [float(v) for v in sums / np.maximum(cnt, 1)]


def _chunks(values: Any, n: int, rows: int, cols: int, column: bool):
    if column:
        step = max(1, CHUNK // cols)
        for r in range(0, rows, step):
            hi = min(rows, r + step)
            yield r * cols, _read(values, r * cols, hi * cols).reshape(hi - r, cols)
    else:
        for lo in range(0, n, CHUNK):
            yield lo, _read(values, lo, min(n, lo + CHUNK))


def _spectral(shape: tuple[int, ...], n: int, values: Any) -> float | None:
    if len(shape) < 2:
        return None
    rows = shape[0]
    if n == 0 or rows == 0:
        return 0.0
    cols = n // rows

    def pick(N: int) -> np.ndarray:
        return np.unique(np.linspace(0, N - 1, min(N, SVD_CAP)).round().astype(np.int64))

    ri, ci = pick(rows), pick(cols)
    idx = (ri[:, None] * cols + ci[None, :]).ravel()
    sub = np.nan_to_num(np.asarray(_gather(values, idx), dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    sub = sub.reshape(len(ri), len(ci))
    with np.errstate(all="ignore"):
        e = np.linalg.svd(sub, compute_uv=False) ** 2
        tot = e.sum()
        if tot == 0 or not math.isfinite(tot):
            return 0.0
        k = max(1, math.ceil(0.1 * len(e)))
        return _safe(e[:k].sum() / tot)


def tensor_descriptors(shape: tuple[int, ...], values: Any) -> tuple[dict[str, float | None], list[float]]:
    shape = tuple(int(s) for s in shape)
    n = int(values.size)
    spectral = _spectral(shape, n, values)
    if n == 0:
        return ({"rms": 0.0, "kurtosis": 0.0, "outlier_fraction": 0.0, "spectral_decay": spectral},
                [0.0] * PROFILE_BINS)
    rows = shape[0] if len(shape) >= 2 else 1
    cols = n // rows if rows else n
    column = len(shape) >= 2 and rows >= 2 and cols <= CHUNK
    s1 = s2 = 0.0
    colsq = np.zeros(cols) if column else None
    binsum = np.zeros(PROFILE_BINS)
    bincnt = np.zeros(PROFILE_BINS)
    small = None
    with np.errstate(all="ignore"):
        for lo, x in _chunks(values, n, rows, cols, column):
            s1 += float(x.sum())
            s2 += float((x * x).sum())
            if column:
                colsq += (x * x).sum(0)
            elif n >= PROFILE_BINS:
                b = ((lo + np.arange(len(x))) * PROFILE_BINS) // n
                binsum += np.bincount(b, weights=np.abs(x), minlength=PROFILE_BINS)
                bincnt += np.bincount(b, minlength=PROFILE_BINS)
            else:
                small = np.abs(x)
        mean = s1 / n
        rms = math.sqrt(s2 / n)
        m2 = m4 = 0.0
        out = 0
        for _, x in _chunks(values, n, rows, cols, column):
            d = x - mean
            m2 += float((d * d).sum())
            m4 += float((d ** 4).sum())
            out += int((np.abs(x) > 6 * rms).sum())
        var = m2 / n
        kurt = 0.0 if var <= 1e-12 * rms * rms else _safe(m4 / n / (var * var) - 3.0)
    if column:
        profile = _resample(np.sqrt(colsq))
    elif small is None:
        profile = [float(v) for v in binsum / np.maximum(bincnt, 1)]
    else:
        profile = _resample(small)
    profile = [_safe(v) for v in profile]
    return ({"rms": _safe(rms), "kurtosis": kurt, "outlier_fraction": out / n,
             "spectral_decay": spectral}, profile)


def tensor_entry(name: str, shape: tuple[int, ...], values: Any) -> dict:
    layer, role = classify(name)
    desc, profile = tensor_descriptors(shape, values)
    return {"name": name, "layer": layer, "role": role, "descriptors": desc, "profile": profile}


def _lg(x: float) -> float:
    return math.log10(max(x, 0.0) + EPS)


def model_vector(entries: list[dict]) -> list[float]:
    vec: list[float] = []
    for role in ROLES:
        es = [e for e in entries if e["role"] == role]
        if not es:
            vec += [0.0] * 12
            continue
        d = [e["descriptors"] for e in es]
        vec += [float(np.mean([_lg(x["rms"]) for x in d])),
                float(np.mean([x["kurtosis"] for x in d])),
                float(np.mean([x["outlier_fraction"] for x in d])),
                float(np.mean([x["spectral_decay"] or 0.0 for x in d]))]
        prof = np.mean([e["profile"] for e in es], axis=0).reshape(8, 4).mean(1)
        vec += [_lg(float(p)) for p in prof]
    layered = [e for e in entries if isinstance(e["layer"], int)]
    terc: list[list[dict]] = [[], [], []]
    if layered:
        lo = min(e["layer"] for e in layered)
        hi = max(e["layer"] for e in layered)
        for e in layered:
            t = (e["layer"] - lo) / (hi - lo) if hi > lo else 0.0
            terc[min(2, int(t * 3))].append(e["descriptors"])
    for g in terc:
        if g:
            vec += [float(np.mean([_lg(x["rms"]) for x in g])), float(np.mean([x["kurtosis"] for x in g]))]
        else:
            vec += [0.0, 0.0]
    return [_safe(v) for v in vec]


def model_fingerprint(path) -> dict:
    entries = [tensor_entry(n, s, v) for n, s, v in read_values(path)]
    return {"version": FINGERPRINT_VERSION, "vector": model_vector(entries), "tensors": entries}


UNMATCHED = 1.0  # cost of a tensor with no counterpart; about a x10 rms difference


def tensor_distance(a: dict, b: dict) -> float:
    """Mean of five non-negative terms (log10 rms, kurtosis, outlier fraction,
    spectral decay, log profile) between two fingerprint `tensors` entries."""
    da, db = a["descriptors"], b["descriptors"]
    ka, kb = da["kurtosis"], db["kurtosis"]
    pa, pb = np.asarray(a["profile"], dtype=np.float64), np.asarray(b["profile"], dtype=np.float64)
    terms = [
        abs(_lg(da["rms"]) - _lg(db["rms"])),
        abs(ka - kb) / (1 + abs(ka) + abs(kb)),
        abs(da["outlier_fraction"] - db["outlier_fraction"]),
        abs((da["spectral_decay"] or 0.0) - (db["spectral_decay"] or 0.0)),
        float(np.mean(np.abs(np.log10(np.maximum(pa, 0.0) + EPS) - np.log10(np.maximum(pb, 0.0) + EPS)))),
    ]
    return _safe(float(np.mean(terms)))


def _groups(fp: dict) -> dict:
    g: dict = {}
    for t in fp["tensors"]:
        g.setdefault((t["layer"], t["role"]), []).append(t)
    for v in g.values():  # name-independent order, so HF and GGUF naming pair alike
        v.sort(key=lambda t: (t["descriptors"]["rms"], t["descriptors"]["kurtosis"], t["name"]))
    return g


def fingerprint_distance(fa: dict, fb: dict) -> float:
    """Average per-tensor distance over tensors matched by (layer, role).
    Tensors without a counterpart (either side) each count UNMATCHED (penalized,
    not ignored). Two empty fingerprints are 0.0; one empty is UNMATCHED."""
    ga, gb = _groups(fa), _groups(fb)
    total, pairs, unmatched = 0.0, 0, 0
    for key in set(ga) | set(gb):
        xs, ys = ga.get(key, []), gb.get(key, [])
        k = min(len(xs), len(ys))
        total += sum(tensor_distance(x, y) for x, y in zip(xs, ys))
        pairs += k
        unmatched += len(xs) + len(ys) - 2 * k
    n = pairs + unmatched
    return 0.0 if n == 0 else _safe((total + UNMATCHED * unmatched) / n)


def model_distances(fps: list[dict]) -> list[list[float]]:
    n = len(fps)
    m = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            m[i][j] = m[j][i] = fingerprint_distance(fps[i], fps[j])
    return m
