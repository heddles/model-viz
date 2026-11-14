"""Block-aggregated view of one tensor plus detected patterns (no prose; see roles.py).

The tensor is treated as a matrix: rows = shape[0] (output features), cols =
product(shape[1:]) (input features); 1-D tensors are 1 x N. GGUF shapes are already
reversed into row-major order by the reader (GGUF stores dims innermost-first, i.e.
[in, out]), so for both formats rows are output features and cols input features and
no transpose is needed here.

One streaming pass over row chunks (<= CHUNK_ELEMS elements, float32) computes the block
grid, full-resolution row/col statistics and a strided sample. Mean/rms/maxabs/min/max/
zero_fraction/nonfinite_count are exact; histogram, kurtosis and distinct_sample come from
a deterministic strided sample (the whole tensor when numel <= SAMPLE_CAP).
Note: NVFP4/MXFP8/GGUF values are dequantized one row chunk at a time by their readers.
"""

from __future__ import annotations

import base64
import math
from typing import Any

import numpy as np

CHUNK_ELEMS = 8 << 20
SAMPLE_CAP = 4 << 20
DISTINCT_SAMPLE = 65536
HIST_BINS = 64
MAX_PATTERN_ITEMS = 8
HEAVY_TAIL_MIN_RATIO = 6.0   # peak / RMS; high kurtosis alone also fires on very tight distributions
HEAVY_TAIL_MIN_ELEMS = 4096
VALUES_CAP = 65536           # 1-D tensors up to this size ship every channel value


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def _blocks(n: int, max_blocks: int) -> tuple[int, int, np.ndarray]:
    """(blocks, block size, start offsets): every index lands in exactly one block."""
    g = max(1, min(n, max_blocks))
    b = -(-n // g)
    g = -(-n // b)
    return g, b, np.arange(g, dtype=np.int64) * b


def _read_rows(values: Any, r0: int, r1: int, cols: int) -> np.ndarray:
    lo, hi = r0 * cols, r1 * cols
    if isinstance(values, np.ndarray):
        raw = values.reshape(-1)[lo:hi]
    else:
        raw = values.read_span(lo, hi)
    return np.asarray(raw).astype(np.float32, copy=False).reshape(r1 - r0, cols)


def _runs(idx: np.ndarray, limit: int = MAX_PATTERN_ITEMS) -> list[list[int]]:
    """Contiguous runs [lo, hi_exclusive) of sorted unique indices (first ``limit``)."""
    if idx.size == 0:
        return []
    idx = np.sort(idx)
    cuts = np.flatnonzero(np.diff(idx) != 1) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [idx.size]))
    return [[int(idx[s]), int(idx[e - 1]) + 1] for s, e in list(zip(starts, ends))[:limit]]


def _line_patterns(axis: str, rms: np.ndarray) -> list[dict]:
    n = rms.size
    if n < 8:
        return []
    med = float(np.median(rms))
    out: list[dict] = []
    dead = np.flatnonzero(rms == 0)
    if dead.size:
        out.append({"kind": f"{axis}_dead", "axis": axis, "indices": [int(i) for i in dead[:MAX_PATTERN_ITEMS]],
                    "ranges": _runs(dead), "ratio": 0.0, "count": int(dead.size)})
    if med <= 0:
        return out
    ratio = rms / med
    sigma = max(1.4826 * float(np.median(np.abs(rms - med))), 1e-12)
    hi = np.flatnonzero((ratio >= 1.5) & ((rms - med) >= 4 * sigma))
    if hi.size:
        top = hi[np.argsort(-rms[hi], kind="stable")][:MAX_PATTERN_ITEMS]
        out.append({"kind": f"{axis}_high", "axis": axis, "indices": [int(i) for i in top],
                    "ranges": _runs(hi), "ratio": float(ratio[top[0]]), "count": int(hi.size)})
    lo = np.flatnonzero((rms > 0) & (ratio <= 0.25))
    if lo.size:
        weak = lo[np.argsort(ratio[lo], kind="stable")][:MAX_PATTERN_ITEMS]
        out.append({"kind": f"{axis}_low", "axis": axis, "indices": [int(i) for i in weak],
                    "ranges": _runs(lo), "ratio": float(ratio[weak[0]]), "count": int(lo.size)})
    return out


def _group_pattern(row_sumsq: np.ndarray, cols: int, group_size: int) -> dict | None:
    rows = row_sumsq.size
    if group_size < 1 or rows % group_size or rows // group_size < 2:
        return None
    g = np.sqrt(row_sumsq.reshape(-1, group_size).sum(axis=1) / (group_size * cols))
    pos = g[g > 0]
    if pos.size < 2 or float(pos.max() / pos.min()) <= 2.0:
        return None
    med = float(np.median(pos))
    dev = np.where(g > 0, np.abs(np.log(np.maximum(g, 1e-300) / med)), np.inf)
    order = np.argsort(-dev, kind="stable")[:MAX_PATTERN_ITEMS]
    return {"kind": "row_block_structure", "axis": "row", "indices": [int(i) for i in order],
            "ranges": [], "ratio": float(pos.max() / pos.min()), "count": int(g.size),
            "group_size": int(group_size)}


def inspect_tensor(shape: tuple[int, ...], values: Any, max_grid: int = 256, max_profile: int = 8192,
                   group_size: int | None = None) -> dict:
    """Summarize one tensor (see module docstring). ``values`` is anything the readers return
    (memmap array or an object with ``size`` and ``read_span``). Raises ValueError if empty."""
    numel = int(values.size)
    if numel == 0:
        raise ValueError("tensor is empty")
    rows = int(shape[0]) if len(shape) >= 2 and shape[0] > 0 else 1
    cols = numel // rows
    if rows * cols != numel:
        rows, cols = 1, numel
    gr, rb, r_starts = _blocks(rows, max_grid)
    gc, cb, c_starts = _blocks(cols, max_grid)

    g_sum = np.zeros((gr, gc))
    g_sq = np.zeros((gr, gc))
    g_max = np.zeros((gr, gc), dtype=np.float32)
    g_bad = np.zeros((gr, gc))
    row_sq = np.zeros(rows)
    row_max = np.zeros(rows, dtype=np.float32)
    row_bad = np.zeros(rows)
    col_sq = np.zeros(cols)
    col_max = np.zeros(cols, dtype=np.float32)
    col_bad = np.zeros(cols)
    vmin, vmax = math.inf, -math.inf
    zeros = 0
    bad_total = 0

    stride = max(1, -(-numel // SAMPLE_CAP))
    samples: list[np.ndarray] = []
    step_rows = max(rb, (CHUNK_ELEMS // cols) // rb * rb)
    for r0 in range(0, rows, step_rows):
        r1 = min(r0 + step_rows, rows)
        x = _read_rows(values, r0, r1, cols)
        lo_r = np.arange(0, r1 - r0, rb)
        blk = slice(r0 // rb, r0 // rb + lo_r.size)
        fin = np.isfinite(x)
        clean = bool(fin.all())
        if not clean:
            bad = ~fin
            x = np.where(fin, x, np.float32(0))
            bi = bad.astype(np.int32)
            bad_total += int(bad.sum())
            row_bad[r0:r1] = bi.sum(axis=1)
            col_bad += bi.sum(axis=0)
            g_bad[blk] = np.add.reduceat(np.add.reduceat(bi, c_starts, axis=1), lo_r, axis=0)
        a = np.abs(x)
        sq = a * a
        g_sum[blk] = np.add.reduceat(np.add.reduceat(x, c_starts, axis=1, dtype=np.float64), lo_r, axis=0)
        csq = np.add.reduceat(sq, c_starts, axis=1, dtype=np.float64)
        cmx = np.maximum.reduceat(a, c_starts, axis=1)
        g_sq[blk] = np.add.reduceat(csq, lo_r, axis=0)
        g_max[blk] = np.maximum.reduceat(cmx, lo_r, axis=0)
        row_sq[r0:r1] = csq.sum(axis=1)
        row_max[r0:r1] = cmx.max(axis=1)
        col_sq += sq.sum(axis=0, dtype=np.float64)
        np.maximum(col_max, a.max(axis=0), out=col_max)
        if clean:
            vmin = min(vmin, float(x.min()))
            vmax = max(vmax, float(x.max()))
            zeros += x.size - int(np.count_nonzero(x))
        else:
            vmin = min(vmin, float(np.where(fin, x, np.inf).min()))
            vmax = max(vmax, float(np.where(fin, x, -np.inf).max()))
            zeros += int(np.count_nonzero(fin & (x == 0)))
        off = (-r0 * cols) % stride
        s = x.reshape(-1)[off::stride]
        if not clean:
            s = s[fin.reshape(-1)[off::stride]]
        samples.append(np.array(s, dtype=np.float32))
        del x, fin, a, sq

    # block grid
    rcount = np.minimum(r_starts + rb, rows) - r_starts
    ccount = np.minimum(c_starts + cb, cols) - c_starts
    cnt = np.maximum(rcount[:, None] * ccount[None, :] - g_bad, 1)
    grid = {"rows": gr, "cols": gc, "row_block": rb, "col_block": cb,
            "mean": _b64(g_sum / cnt), "rms": _b64(np.sqrt(g_sq / cnt)), "maxabs": _b64(g_max)}

    n_fin = numel - bad_total
    row_rms = np.sqrt(row_sq / np.maximum(cols - row_bad, 1))
    col_rms = np.sqrt(col_sq / np.maximum(rows - col_bad, 1))

    def profile(sq: np.ndarray, mx: np.ndarray, per: float, bins: int, med: float) -> dict:
        k = 1 if sq.size <= bins else -(-sq.size // bins)
        if k == 1:
            return {"bin": 1, "rms": _b64(np.sqrt(sq / per)), "maxabs": _b64(mx), "median_rms": med}
        st = np.arange(0, sq.size, k)
        return {"bin": k, "rms": _b64(np.sqrt(np.add.reduceat(sq, st) / (per * k))),
                "maxabs": _b64(np.maximum.reduceat(mx, st)), "median_rms": med}

    row_med, col_med = float(np.median(row_rms)), float(np.median(col_rms))
    sample = np.concatenate(samples) if samples else np.zeros(0, dtype=np.float32)
    samples.clear()
    sample = sample[np.isfinite(sample)]
    ssq = float(row_sq.sum())
    mean = float(g_sum.sum()) / n_fin if n_fin else math.nan
    rms = math.sqrt(ssq / n_fin) if n_fin else math.nan
    std = math.sqrt(max(rms * rms - mean * mean, 0.0)) if n_fin else math.nan
    kurt = 0.0
    if sample.size > 3:
        d = sample.astype(np.float64) - float(sample.mean(dtype=np.float64))
        m2 = float(np.mean(d * d))
        kurt = float(np.mean(d ** 4)) / (m2 * m2) - 3.0 if m2 > 0 else 0.0
    maxabs = float(row_max.max()) if n_fin else math.nan
    stats = {"mean": mean, "std": std, "rms": rms, "maxabs": maxabs,
             "min": vmin if n_fin else math.nan, "max": vmax if n_fin else math.nan,
             "zero_fraction": zeros / numel, "nonfinite_count": bad_total,
             "kurtosis": kurt, "numel": numel}

    lo_e, hi_e = (vmin, vmax) if n_fin else (0.0, 1.0)
    if hi_e <= lo_e:
        lo_e, hi_e = lo_e - 0.5, hi_e + 0.5
    counts, edges = np.histogram(sample, bins=HIST_BINS, range=(lo_e, hi_e))
    if sample.size and sample.size < n_fin:
        counts = np.rint(counts * (n_fin / sample.size)).astype(np.int64)
    histogram = {"edges": [float(e) for e in edges], "counts": [int(c) for c in counts]}

    if sample.size:
        dstep = max(1, sample.size // DISTINCT_SAMPLE) | 1
        distinct = int(np.unique(sample[::dstep][:DISTINCT_SAMPLE]).size)
    else:
        distinct = 0

    patterns: list[dict] = []
    patterns += _line_patterns("col", col_rms)
    patterns += _line_patterns("row", row_rms)
    if distinct <= 512 and numel > 4096:
        patterns.append({"kind": "discrete_levels", "axis": None, "indices": [], "ranges": [],
                         "ratio": float(distinct), "count": distinct})
    if (numel >= HEAVY_TAIL_MIN_ELEMS and kurt > 10 and rms and math.isfinite(rms)
            and math.isfinite(maxabs) and maxabs / rms >= HEAVY_TAIL_MIN_RATIO):
        k_sigma = np.abs(sample - mean) > 6 * std if std > 0 else np.zeros(sample.size, bool)
        over = int(round(float(k_sigma.sum()) * (n_fin / max(sample.size, 1))))
        patterns.append({"kind": "heavy_tail", "axis": None, "indices": [], "ranges": [],
                         "ratio": float(maxabs / rms), "count": over})
    if stats["zero_fraction"] >= 0.5:
        patterns.append({"kind": "sparse", "axis": None, "indices": [], "ranges": [],
                         "ratio": float(stats["zero_fraction"]), "count": zeros})
    if group_size:
        gp = _group_pattern(row_sq, cols, int(group_size))
        if gp:
            patterns.append(gp)

    channel_values = None
    if len(shape) <= 1 and numel <= VALUES_CAP:
        channel_values = _b64(_read_rows(values, 0, 1, cols)[0])

    out = {
        "rows": rows, "cols": cols,
        "orientation": {"rows": "output features (shape[0])", "cols": "input features (product of shape[1:])"},
        "grid": grid,
        "row_profile": profile(row_sq, row_max, cols, max_profile, row_med),
        "col_profile": profile(col_sq, col_max, rows, max_profile, col_med),
        "stats": stats, "histogram": histogram, "distinct_sample": distinct, "patterns": patterns,
    }
    if channel_values is not None:
        out["values"] = channel_values  # exact per-channel values (float32, little endian), signed
    return out
