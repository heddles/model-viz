"""Static weight-space diagnostics for ONE tensor: what its numbers say about how the layer is built.

Everything here is computed from the weights alone (no data, no activations), numpy only, on demand for the tensor
being inspected, and cached by the server. Methods and what each may be taken to mean (see docs/weight-insights.md):

* Spectrum (Martin & Mahoney, JMLR 2021 / Nature Communications 2021, "heavy-tailed self-regularization"): singular
  values of a 2-D matrix, stable rank, entropy effective rank, the share of energy in the top 10% of directions, the
  power-law tail exponent alpha of the eigenvalue density (Clauset-Shalizi-Newman maximum likelihood, KS-chosen
  xmin), and the noise edge a random matrix of the same scale would have (Marchenko-Pastur).
* Attention heads (Elhage et al., Anthropic 2021, "A Mathematical Framework for Transformer Circuits"): q/k/v rows and
  o columns are split into per-head blocks; energy per head.
* Feed-forward memories (Geva et al., EMNLP 2021): rows of gate/up are key neurons, columns of down are value
  vectors; the other axis is the residual-stream channel.
* Outliers (Yu et al. 2024 "The Super Weight"; Dettmers et al. 2022 "LLM.int8()"): extreme isolated weights, and a
  per-tensor round-to-nearest clipping-risk heuristic.

All claims are estimates of THIS tensor's geometry. None of them is a measure of capability or accuracy."""
from __future__ import annotations

import math
import re

import numpy as np

VERSION = 1
MAX_NUMEL = 64_000_000        # larger tensors (a 150k-token embedding) are skipped, never half-computed
EXACT_DIM = 1024              # smaller side up to this: exact eigenvalues of the Gram matrix; above: randomized top-k
SKETCH_K = 128
SKETCH_POWER = 2
MIN_SPECTRUM_DIM = 8
MIN_ALPHA_DIM = 32
MIN_TAIL = 10
TOP_SPIKES = 5
CHART_POINTS = 96

# ---------------------------------------------------------------------------------------------- spectrum

def _chunk_rows(w: np.ndarray, size: int = 4_000_000):
    step = max(1, size // max(1, w.shape[1]))
    for i in range(0, w.shape[0], step):
        yield w[i:i + step]


def _gram(w: np.ndarray) -> tuple[np.ndarray, bool]:
    """A^T A of the tall orientation (float32 products, float64 total), plus whether w was transposed."""
    tall = w.shape[0] >= w.shape[1]
    a = w if tall else w.T
    g = np.zeros((a.shape[1], a.shape[1]), np.float64)
    for part in _chunk_rows(np.ascontiguousarray(a) if not tall else a):
        g += part.T @ part
    return g, not tall


def _topk_eigs(g: np.ndarray, k: int) -> np.ndarray:
    """Largest k eigenvalues of a symmetric PSD matrix by randomized subspace iteration (deterministic seed)."""
    d = g.shape[0]
    rng = np.random.default_rng(0)
    q = np.linalg.qr(g @ rng.standard_normal((d, min(d, k + 10))))[0]
    for _ in range(SKETCH_POWER):
        q = np.linalg.qr(g @ q)[0]
    b = q.T @ g @ q
    return np.sort(np.linalg.eigvalsh((b + b.T) / 2))[::-1][:k]


def eigenvalues(w: np.ndarray) -> dict:
    """Eigenvalues lambda_i = sigma_i^2 of w^T w, descending. ``lam`` has the matrix's smaller side as length; when
    only the top k were computed (``exact`` False) the rest is the leftover Frobenius energy spread evenly."""
    m, n = w.shape
    d = min(m, n)
    g, _ = _gram(w)
    fro2 = float(np.trace(g))
    if d <= EXACT_DIM:
        lam = np.clip(np.linalg.eigvalsh(g)[::-1], 0.0, None)
        return {"lam": lam, "fro2": fro2, "exact": True, "k": d}
    k = SKETCH_K
    top = np.clip(_topk_eigs(g, k), 0.0, None)
    rest = max(fro2 - float(top.sum()), 0.0)
    lam = np.concatenate([top, np.full(d - k, rest / (d - k))])
    return {"lam": lam, "fro2": fro2, "exact": False, "k": k}


def fit_alpha(lam: np.ndarray, min_tail: int = MIN_TAIL) -> dict | None:
    """Power-law exponent alpha of the eigenvalue density rho(lambda) ~ lambda^-alpha (Clauset-Shalizi-Newman:
    continuous maximum likelihood above xmin, xmin chosen by the smallest Kolmogorov-Smirnov distance).

    Returns {"alpha", "xmin", "n_tail", "ks"} or None when there are too few points. An estimate, noisy for small
    tails; the tail it fits is the upper end of the spectrum."""
    x = np.sort(np.asarray(lam, float))
    x = x[x > max(float(x[-1]) * 1e-12, 1e-300)] if x.size else x
    n = x.size
    if n < min_tail + 2:
        return None
    cand = np.unique(np.linspace(0, n - min_tail, num=min(64, n - min_tail + 1)).astype(int))
    best = None
    for i in cand:
        xmin = x[i]
        tail = x[i:]
        s = float(np.sum(np.log(tail / xmin)))
        if s <= 0:
            continue
        a = 1.0 + tail.size / s
        emp = (np.arange(tail.size) + 1.0) / tail.size
        model = 1.0 - (tail / xmin) ** (1.0 - a)
        ks = float(np.max(np.abs(emp - model)))
        if best is None or ks < best["ks"]:
            best = {"alpha": float(a), "xmin": float(xmin), "n_tail": int(tail.size), "ks": ks}
    return best


def alpha_regime(alpha: float | None) -> dict | None:
    """The reading of alpha, with the thresholds of the brief. Martin & Mahoney's commonly cited well-trained range is
    about 2 to 6 (loose at the top, it depends on the matrix's aspect ratio); 70-80% of the layers they measured fell in
    (2, 4). Heuristic bands, for comparing layers and models of one family."""
    if alpha is None or not math.isfinite(alpha):
        return None
    if alpha < 2:
        return {"id": "over_concentrated", "label": "Over-concentrated",
                "text": "A few directions dominate the matrix (a very heavy tail)."}
    if alpha <= 4:
        return {"id": "well_correlated", "label": "Well-correlated",
                "text": "A heavy-tailed spectrum: learned feature correlations stand out from the random bulk."}
    if alpha <= 6:
        return {"id": "weakly_correlated", "label": "Weakly correlated",
                "text": "Closer to the random bulk, with a lighter tail: structure is still developing or is mild."}
    return {"id": "under_structured", "label": "Under-structured",
            "text": "Looks like a near-random matrix: little structure beyond noise."}


def noise_edge_sigma(shape: tuple[int, int], fro2: float) -> float:
    """Largest singular value a matrix of pure iid noise with the same overall scale and shape would have,
    s * (sqrt(m) + sqrt(n)) with s^2 = ||W||_F^2 / (m n) (the Marchenko-Pastur edge). Singular values above it are
    directions that stand out from noise."""
    m, n = shape
    s = math.sqrt(fro2 / (m * n)) if m * n else 0.0
    return s * (math.sqrt(m) + math.sqrt(n))


def _log_points(n: int, count: int) -> np.ndarray:
    """Indices 0..n-1, dense at the start, thinned on a log scale (always includes 0 and n-1)."""
    if n <= count:
        return np.arange(n)
    return np.unique(np.round(np.geomspace(1, n, count)).astype(int) - 1)


def spectral(w: np.ndarray) -> dict | None:
    """Spectral health of a 2-D matrix; None for 1-D or tiny matrices."""
    if w.ndim != 2 or min(w.shape) < MIN_SPECTRUM_DIM:
        return None
    e = eigenvalues(w)
    lam, fro2, d = e["lam"], e["fro2"], len(e["lam"])
    total = float(lam.sum())
    if not total > 0:
        return None
    p = lam / total
    p = p[p > 0]
    top10 = int(math.ceil(0.1 * d))
    sig = np.sqrt(lam)
    edge = noise_edge_sigma(w.shape, fro2)
    idx = _log_points(e["k"], CHART_POINTS)
    out = {
        "exact": e["exact"], "method": "exact eigenvalues of W^T W" if e["exact"] else
        f"randomized top-{e['k']} eigenvalues (the rest of the energy is spread evenly)",
        "dim": d, "largest_sigma": float(sig[0]),
        "stable_rank": total / float(lam[0]),
        "effective_rank": float(math.exp(-float(np.sum(p * np.log(p))))),
        "top10_energy": float(lam[:top10].sum() / total),
        "above_noise": int(np.sum(sig[:e["k"]] > edge)),
        "noise_edge_sigma": float(edge),
        "chart": {"rank": [int(i) + 1 for i in idx], "sigma": [float(sig[i]) for i in idx]},
    }
    out["capacity_used"] = out["effective_rank"] / d
    if d >= MIN_ALPHA_DIM:
        fit = fit_alpha(lam[:e["k"]] if not e["exact"] else lam)
        if fit:
            out["alpha"] = fit
            out["regime"] = alpha_regime(fit["alpha"])
    return out

# ---------------------------------------------------------------------------------------------- roles

_KINDS = (
    ("q", r"(^|[._])(q_proj|attn_q|wq|query)(\.|_|$)"), ("k", r"(^|[._])(k_proj|attn_k|wk|key)(\.|_|$)"),
    ("v", r"(^|[._])(v_proj|attn_v|wv|value)(\.|_|$)"),
    ("o", r"(^|[._])(o_proj|attn_output|wo|out_proj)(\.|_|$)"),
    ("gate", r"(^|[._])(gate_proj|ffn_gate|w1)(\.|_|$)"), ("up", r"(^|[._])(up_proj|ffn_up|w3)(\.|_|$)"),
    ("down", r"(^|[._])(down_proj|ffn_down|w2)(\.|_|$)"),
    ("embed", r"(embed_tokens|token_embd|wte|embeddings?\.word)"), ("head", r"(^|[._])(lm_head|output)\.weight$"),
)


def kind_of(name: str, ndim: int) -> str:
    n = str(name).lower()
    if ndim == 1:
        return "norm" if "norm" in n or "ln" in n else "vector"
    if ".experts." in n or "_exps" in n:
        return "experts"
    for k, rx in _KINDS:
        if re.search(rx, n):
            return k
    return "matrix"

# ---------------------------------------------------------------------------------------------- structure

def _rms(x: np.ndarray, axis=None):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=axis))


def _curve(v: np.ndarray, base: float, count: int = 100) -> list[float]:
    """Descending values divided by ``base``, thinned to ``count`` points."""
    s = np.sort(v)[::-1] / (base if base > 0 else 1.0)
    return [float(s[i]) for i in _log_points(len(s), count)]


def _top(v: np.ndarray, base: float, k: int = 5) -> list[dict]:
    k = min(k, len(v))
    idx = np.argpartition(v, -k)[-k:]
    idx = idx[np.argsort(v[idx])[::-1]]
    return [{"index": int(i), "rms": float(v[i]), "ratio": float(v[i] / base) if base > 0 else None} for i in idx]


def heads(w: np.ndarray, group: dict, axis: int, config: dict | None, kind: str) -> dict | None:
    """Per-head energy of an attention projection. ``axis`` 0: rows are split into heads (q, k, v); 1: columns (o)."""
    size, count = int(group["size"]), int(group["count"])
    if count < 2 or size < 1 or w.shape[axis] != size * count:
        return None
    blocks = w.reshape(count, size, w.shape[1]) if axis == 0 else w.reshape(w.shape[0], count, size).transpose(1, 0, 2)
    rms = _rms(blocks, axis=(1, 2))
    peak = np.max(np.abs(blocks), axis=(1, 2))
    ss = np.sum(np.square(blocks, dtype=np.float64), axis=(1, 2))
    med = float(np.median(rms))
    rel = rms / med if med > 0 else np.ones_like(rms)
    prr = np.where(rms > 0, peak / np.where(rms > 0, rms, 1), 0.0)
    nh = (config or {}).get("num_heads")
    nkv = (config or {}).get("num_kv_heads")
    gqa = bool(nh and nkv and nkv < nh and kind in ("k", "v") and count == nkv)
    label = "KV head" if gqa else "head"
    out = {"label": label, "count": count, "size": size, "axis": "rows" if axis == 0 else "columns",
           "median_rms": med, "gqa": gqa, "group": int(nh // nkv) if gqa else None,
           "heads": [{"index": i, "rms": float(rms[i]), "rel_rms": float(rel[i]), "peak_ratio": float(prr[i]),
                      "share": float(ss[i] / ss.sum()) if ss.sum() > 0 else 0.0} for i in range(count)]}
    out["strongest"] = int(np.argmax(rel))
    out["quietest"] = int(np.argmin(rel))
    out["sharpest"] = int(np.argmax(prr))
    return out


def memory(w: np.ndarray, kind: str) -> dict | None:
    """Key-value memory reading of a feed-forward matrix (Geva et al. 2021). gate/up: rows are key neurons,
    columns are residual-stream input channels. down: columns are value vectors (one per neuron), rows are
    residual-stream output channels."""
    if kind not in ("gate", "up", "down") or w.ndim != 2:
        return None
    n_axis = 0 if kind in ("gate", "up") else 1
    neuron = _rms(w, axis=1 - n_axis)
    channel = _rms(w, axis=n_axis)
    nmed, cmed = float(np.median(neuron)), float(np.median(channel))
    dead = np.flatnonzero(neuron < 0.05 * nmed) if nmed > 0 else np.array([], int)
    energy = np.sort(np.square(neuron, dtype=np.float64))[::-1]
    top1 = max(1, int(round(0.01 * len(energy))))
    hot = _top(channel, cmed)
    return {
        "neuron_role": "key neurons (rows)" if kind != "down" else "value vectors (columns)",
        "channel_role": "residual-stream input channels (columns)" if kind != "down" else "residual-stream output channels (rows)",
        "neurons": int(len(neuron)), "channels": int(len(channel)),
        "neuron_median_rms": nmed, "channel_median_rms": cmed,
        "dead": {"count": int(dead.size), "fraction": float(dead.size / len(neuron)), "examples": [int(i) for i in dead[:5]]},
        "top_neurons": _top(neuron, nmed), "hot_channels": hot,
        "hot_channel_count": int(np.sum(channel > 4 * cmed)) if cmed > 0 else 0,
        "top1pct_energy": float(energy[:top1].sum() / energy.sum()) if energy.sum() > 0 else 0.0,
        "neuron_curve": _curve(neuron, nmed), "channel_curve": _curve(channel, cmed),
    }


def lines(w: np.ndarray) -> dict:
    """Row and column energy for any other 2-D matrix: the strongest rows and columns against the median."""
    row, col = _rms(w, axis=1), _rms(w, axis=0)
    rm, cm = float(np.median(row)), float(np.median(col))
    return {"rows": int(len(row)), "cols": int(len(col)), "top_rows": _top(row, rm), "top_cols": _top(col, cm),
            "row_curve": _curve(row, rm), "col_curve": _curve(col, cm)}


def gains(v: np.ndarray) -> dict:
    """A 1-D norm gain (or bias): typical value, spread, and the channels far from typical."""
    v = np.asarray(v, np.float64).reshape(-1)
    med = float(np.median(v))
    a = np.abs(v)
    amed = float(np.median(a))
    order = np.argsort(a)[::-1][:5]
    return {"count": int(v.size), "median": med, "min": float(v.min()), "max": float(v.max()),
            "top_channels": [{"index": int(i), "value": float(v[i]), "ratio": float(a[i] / amed) if amed > 0 else None}
                             for i in order],
            "outlier_count": int(np.sum(a > 4 * amed)) if amed > 0 else 0}

# ---------------------------------------------------------------------------------------------- outliers

def _quantile_sample(a: np.ndarray, cap: int = 4_000_000) -> np.ndarray:
    flat = a.reshape(-1)
    return flat[:: max(1, flat.size // cap)]


def outliers(w: np.ndarray, kind: str) -> dict:
    """Extreme single weights, their coordinates, and a per-tensor quantization clipping-risk heuristic."""
    a = np.abs(w)
    n = a.size
    rms = float(math.sqrt(float(np.sum(np.square(w, dtype=np.float64))) / n)) if n else 0.0
    samp = _quantile_sample(a)
    med = float(np.median(samp))
    p999 = float(np.quantile(samp, 0.999)) if samp.size else 0.0
    mx = float(a.max()) if n else 0.0
    k = min(TOP_SPIKES, n)
    flat = a.reshape(-1)
    # the k largest without a full partition of every weight: lower a threshold from the maximum until k are above it
    thr, cand = mx * 0.7, np.array([], int)
    while True:
        cand = np.flatnonzero(flat >= thr)
        if cand.size >= k or thr <= 0:
            break
        thr = thr * 0.7 if thr > mx * 1e-6 else 0.0
    idx = cand[np.argsort(flat[cand])[::-1][:k]]
    cols = w.shape[1] if w.ndim == 2 else n
    spikes = []
    for i in idx:
        r, c = (int(i) // cols, int(i) % cols) if w.ndim == 2 else (0, int(i))
        v = float(w.reshape(-1)[i])
        if w.ndim == 2 and w.shape[0] > 1 and w.shape[1] > 1:
            rr = np.delete(w[r].astype(np.float64), c)
            cc = np.delete(w[:, c].astype(np.float64), r)
            row_rms, col_rms = float(_rms(rr)), float(_rms(cc))
        else:
            row_rms = col_rms = rms
        spikes.append({"row": r, "col": c, "value": v, "ratio_rms": abs(v) / rms if rms else None,
                       "ratio_median": abs(v) / med if med else None,
                       "ratio_row": abs(v) / row_rms if row_rms else None, "ratio_col": abs(v) / col_rms if col_rms else None,
                       "isolated": bool(row_rms and col_rms and abs(v) >= 8 * row_rms and abs(v) >= 8 * col_rms)})
    kurt = 0.0
    sw = _quantile_sample(w)
    if sw.size > 3:
        d = sw.astype(np.float64) - float(sw.mean(dtype=np.float64))
        m2 = float(np.mean(d * d))
        kurt = float(np.mean(d ** 4)) / (m2 * m2) - 3.0 if m2 > 0 else 0.0
    # Per-tensor round-to-nearest with one absmax scale: the quantization step is max|w| / levels. In units of the typical
    # weight (RMS) that is what a single outlier costs everyone else. A bell curve of N weights already has
    # max ~ sqrt(2 ln N) RMS, so the INT4 verdict asks how much heavier than a bell curve the tail is; the INT8 verdict
    # asks whether the step gets comparable to the typical weight. Heuristics, not accuracy predictions.
    s4 = mx / (7 * rms) if rms else None
    s8 = mx / (127 * rms) if rms else None
    bell_max = math.sqrt(2 * math.log(max(n, 2)))
    excess = (mx / rms) / bell_max if rms else None

    def level(v: float | None, mid: float, hi: float) -> str:
        return "unknown" if v is None else "high" if v >= hi else "moderate" if v >= mid else "low"

    q = {"max_over_rms": mx / rms if rms else None, "p999_over_rms": p999 / rms if rms else None,
         "max_over_p999": mx / p999 if p999 else None, "kurtosis": kurt,
         "bell_max_over_rms": bell_max, "tail_vs_bell": excess,
         "step4_over_rms": s4, "step8_over_rms": s8,
         "verdict4": level(excess, 1.6, 3.5), "verdict8": level(s8, 0.15, 0.5)}
    out = {"max": mx, "rms": rms, "median_abs": med, "p999": p999, "spikes": spikes, "quant": q, "super_weight": None}
    top = spikes[0] if spikes else None
    if kind == "down" and top and top["isolated"] and (top["ratio_rms"] or 0) >= 20:
        out["super_weight"] = {"row": top["row"], "col": top["col"], "value": top["value"], "ratio_rms": top["ratio_rms"]}
    return out

# ---------------------------------------------------------------------------------------------- entry point

def compute(w: np.ndarray, name: str, role: dict | None = None, config: dict | None = None) -> dict:
    """Insights for one tensor given as a float32 array (1-D, or 2-D rows x cols). Never raises on odd input."""
    role = role or {}
    kind = kind_of(name, w.ndim)
    out: dict = {"version": VERSION, "name": name, "shape": list(w.shape), "kind": kind, "numel": int(w.size),
                 "spectral": None, "structure": None, "outliers": None, "notes": []}
    if w.size == 0 or not np.isfinite(w).all():
        out["notes"].append("This tensor is empty or holds values that are not numbers, so no diagnostics were computed.")
        return out
    out["outliers"] = outliers(w, kind)
    if w.ndim == 1:
        out["structure"] = {"type": "gains", **gains(w)}
        return out
    try:
        out["spectral"] = spectral(w)
    except np.linalg.LinAlgError:
        out["notes"].append("The spectrum could not be computed for this matrix.")
    if kind in ("q", "k", "v"):
        g = role.get("row_groups")
        h = heads(w, g, 0, config, kind) if g else None
    elif kind == "o":
        g = role.get("col_groups")
        h = heads(w, g, 1, config, kind) if g else None
    else:
        h = None
    if h:
        out["structure"] = {"type": "heads", **h}
    elif kind in ("gate", "up", "down"):
        out["structure"] = {"type": "memory", **memory(w, kind)}
    else:
        out["structure"] = {"type": "lines", **lines(w)}
    return out
