"""Per-layer, per-channel-bin RMS weight terrain (log10), streamed one tensor at a time."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable

import json

import numpy as np

from model_viz.fingerprint import _read, classify
from model_viz.gguf_quant import STATS_CHUNK
from model_viz.readers import read_values

TERRAIN_VERSION = 4
RIDGE_MIN = 0.15
MAX_RIDGES = 5
MAX_RIDGE_LAYERS = 3
STEP_MIN = 0.1
STEP_RATIO = 3.0
MAX_STEPS = 3
MAX_BINS = 64
FLOOR = 1e-12
NOTE_NO_HIDDEN = "No terrain: could not determine the hidden size from tensor shapes."
NOTE_FLAT = "Flat terrain: all weights are constant (zero or identical) or non-finite, so there is no variation to show."
NOTE_NO_LAYERS = "No terrain: no layers could be derived from tensor names."
NOTE_NO_CELLS = ("No terrain: layer-named tensors were found, but none had a shape matching "
                 "the hidden size ({hidden}), so no cells could be built.")


def terrain_hidden(shapes: list[tuple[str, tuple[int, ...]]]) -> int:
    embeds = [(n, s) for n, s in shapes
              if classify(n)[1] == "embed" and len(s) >= 1 and "per_layer" not in n]
    for key in ("token_embd.weight", "embed_tokens"):
        for name, shape in embeds:
            if key in name:
                return int(shape[-1])
    if embeds:
        return int(embeds[0][1][-1])
    c = Counter(int(d) for _, s in shapes if len(s) >= 2 for d in s)
    if not c:
        return 0
    top = max(c.values())
    cands = [d for d in c if c[d] == top]
    if len(cands) > 1:
        # Tied dims (e.g. a lone [hidden, inter] down_proj): prefer the one that
        # lets the most layer tensors count, then the larger dim.
        return max(cands, key=lambda d: (sum(_counted(n, tuple(s), d) for n, s in shapes), d))
    return cands[0]


def hidden_axis(role: str, shape: tuple[int, ...], hidden: int) -> int:
    if role in ("attn_o", "ffn_down"):
        return 0
    if shape[-1] == hidden:
        return len(shape) - 1
    return next(i for i, d in enumerate(shape) if d == hidden)


def bin_edges(hidden: int, bins: int) -> np.ndarray:
    return (np.arange(bins + 1, dtype=np.int64) * hidden) // bins


def channel_sumsq(values, shape, axis: int, chunk: int | None = None) -> np.ndarray:
    hidden = int(shape[axis])
    n = int(values.size)
    post = int(np.prod(shape[axis + 1:], dtype=np.int64))
    step = max(1, (chunk or STATS_CHUNK) // post) * post
    acc = np.zeros(hidden)
    for lo in range(0, n, step):
        hi = min(n, lo + step)
        x = _read(values, lo, hi).reshape(-1, post)
        g = lo // post + np.arange(x.shape[0])
        acc += np.bincount(g % hidden, weights=(x * x).sum(1), minlength=hidden)
    return acc


def _counted(name: str, shape: tuple[int, ...], hidden: int) -> bool:
    layer, role = classify(name)
    if layer is None or len(shape) < 2 or hidden not in shape or 0 in shape:
        return False
    return shape[hidden_axis(role, shape, hidden)] == hidden


_QK_NORM = re.compile(r"(?:^|[._])[qk]_norm(?:[._]|$)|attn_[qk]_norm")


def _is_gain(name: str, shape: tuple[int, ...], hidden: int) -> bool:
    """A per-layer norm gain: a 1-D `.weight` of length hidden with role norm.
    Biases are not gains; q_norm/k_norm (per-head) are excluded."""
    layer, role = classify(name)
    if layer is None or role != "norm" or len(shape) != 1 or shape[0] != hidden:
        return False
    low = name.lower()
    if not low.endswith(".weight") or _QK_NORM.search(low):
        return False
    return True


def counted_tensors(headers, hidden: int | None = None) -> list[str]:
    """Names of the tensors model_terrain reads, from (name, shape) pairs or
    (name, dtype, shape) header rows alone."""
    pairs = [(h[0], tuple(h[-1])) for h in headers]
    hid = terrain_hidden(pairs) if hidden is None else hidden
    if hid == 0:
        return []
    return [n for n, s in pairs if _counted(n, s, hid)]


def _ridges(e, hidden: int, layers=None, layer_bins=None, role_bins=None) -> list[dict]:
    """Maximal runs of bins where e >= RIDGE_MIN, tallest first (not truncated)."""
    B = len(e)
    ridges = []
    b = 0
    while b < B:
        if e[b] >= RIDGE_MIN:
            a = b
            while b + 1 < B and e[b + 1] >= RIDGE_MIN:
                b += 1
            ridge = {"bins": [a, b], "channels": [a * hidden // B, (b + 1) * hidden // B],
                     "height": float(e[a:b + 1].max())}
            if layer_bins is not None and role_bins is not None:
                # Ridge channels are bin-aligned, so bin sums equal the full channel sums.
                sr = {r: float(v[a:b + 1].sum()) for r, v in role_bins.items()}
                sr = {r: v for r, v in sr.items() if v > 0}
                tot = sum(sr.values())
                ridge["roles"] = {r: v / tot for r, v in sorted(sr.items())} if tot > 0 else {}
                ls = np.asarray(layer_bins, float)[:, a:b + 1].sum(1)
                order = np.argsort(-ls, kind="stable")[:MAX_RIDGE_LAYERS]
                ridge["layers"] = [int(layers[i]) for i in order if ls[i] > 0]
            ridges.append(ridge)
        b += 1
    ridges.sort(key=lambda r: -r["height"])
    return ridges


def _norm_ridges(norms, B: int, hidden: int) -> list[dict]:
    rows = [r for r in norms or [] if r is not None]
    if not rows:
        return []
    try:
        n = np.asarray(rows, float)
    except (ValueError, TypeError):
        return []
    if n.ndim != 2 or n.shape[1] != B or not np.isfinite(n).all():
        return []
    dev = n - np.median(n, axis=1)[:, None]
    return _ridges(np.median(dev, axis=0), hidden)[:MAX_RIDGES]


def terrain_summary(heights, layers, hidden: int, layer_bins=None, role_bins=None, norms=None) -> dict:
    neutral = {"median": 0.0, "roughness": 0.0, "depth_trend": 0.0, "ridges": [], "steps": [],
               "norm_ridges": []}
    h = np.asarray(heights, float)
    if h.ndim != 2 or h.size == 0 or not np.isfinite(h).all():
        return neutral
    L, B = h.shape
    m = np.median(h, axis=1)
    dev = h - m[:, None]
    if L == 1:
        trend = 0.0
    else:
        t = np.arange(L) / (L - 1)
        tc = t - t.mean()
        trend = float((tc * (m - m.mean())).sum() / (tc ** 2).sum())
    ridges = _ridges(np.median(dev, axis=0), hidden, layers, layer_bins, role_bins)
    steps = []
    if L > 1:
        d = np.diff(m)
        md = np.median(np.abs(d))
        for i in range(1, L):
            ad = abs(d[i - 1])
            if ad >= STEP_MIN and ad >= STEP_RATIO * md:
                steps.append({"after_layer": int(layers[i - 1]), "before_layer": int(layers[i]),
                              "jump": float(d[i - 1])})
        steps.sort(key=lambda x: -abs(x["jump"]))
    return {"median": float(np.median(h)), "roughness": float(dev.std()), "depth_trend": trend,
            "ridges": ridges[:MAX_RIDGES], "steps": steps[:MAX_STEPS],
            "norm_ridges": _norm_ridges(norms, B, hidden)}


def model_terrain(path, chunk: int | None = None, progress: Callable[[int, int], None] | None = None) -> dict:
    shapes = [(n, tuple(s)) for n, s, _ in read_values(path)]
    hidden = terrain_hidden(shapes)
    if hidden == 0:
        return {"version": TERRAIN_VERSION, "hidden": 0, "bins": 0, "layers": [], "heights": [],
                "note": NOTE_NO_HIDDEN}
    bins = min(MAX_BINS, hidden)
    edges = bin_edges(hidden, bins)
    sums: dict[int, np.ndarray] = {}
    cells: dict[int, list[tuple[str, str, np.ndarray]]] = {}
    counts: dict[int, int] = {}
    nsum: dict[int, np.ndarray] = {}
    ncount: dict[int, int] = {}
    total = len(counted_tensors(shapes, hidden))
    done = 0
    if progress:
        progress(0, total)
    for name, shape, values in read_values(path):
        shape = tuple(shape)
        layer, role = classify(name)
        if _is_gain(name, shape, hidden) and values.size == hidden:
            nsum[layer] = nsum.get(layer, 0) + channel_sumsq(values, shape, 0, chunk)
            ncount[layer] = ncount.get(layer, 0) + 1
            del values
            continue
        if not _counted(name, shape, hidden):
            continue
        if values.size == 0:
            continue
        axis = hidden_axis(role, shape, hidden)
        s = channel_sumsq(values, shape, axis, chunk)
        sums[layer] = sums.get(layer, 0) + s
        cells.setdefault(layer, []).append((name, role, np.add.reduceat(s, edges[:-1])))
        counts[layer] = counts.get(layer, 0) + int(values.size) // hidden
        del values
        done += 1
        if progress:
            progress(done, total)
    if progress and done < total:
        progress(total, total)
    layers = sorted(sums)
    if not layers:
        named = any(classify(n)[0] is not None for n, _ in shapes)
        return {"version": TERRAIN_VERSION, "hidden": hidden, "bins": bins, "layers": [],
                "heights": [], "norms": [],
                "note": NOTE_NO_CELLS.format(hidden=hidden) if named else NOTE_NO_LAYERS}
    heights = []
    for L in layers:
        s = np.add.reduceat(sums[L], edges[:-1])
        nb = counts[L] * np.diff(edges)
        h = np.log10(np.maximum(np.sqrt(s / nb), FLOOR))
        heights.append([float(v) for v in h])
    norms = []
    for L in layers:
        if L not in nsum:
            norms.append(None)
            continue
        g = np.add.reduceat(nsum[L], edges[:-1]) / (ncount[L] * np.diff(edges))
        norms.append([float(v) for v in np.log10(np.maximum(np.sqrt(g), FLOOR))])
    out = {"version": TERRAIN_VERSION, "hidden": hidden, "bins": bins,
           "layers": [int(L) for L in layers], "heights": heights, "norms": norms}
    # Degenerate payloads (no hidden / no layers) deliberately omit "summary".
    layer_bins = np.array([np.add.reduceat(sums[L], edges[:-1]) for L in layers])
    role_bins: dict[str, np.ndarray] = {}
    for L in layers:
        for _, role, bs in cells[L]:
            role_bins[role] = role_bins.get(role, 0) + bs
    out["summary"] = terrain_summary(heights, out["layers"], hidden, layer_bins, role_bins, norms=norms)
    out["_cells"] = {"layers": out["layers"],
                     "rows": {str(L): [{"name": n, "role": r, "bins": [float(v) for v in bs]}
                                       for n, r, bs in cells[L]] for L in layers}}
    flat = [v for row in heights for v in row]
    if len(flat) > 1 and all(np.isfinite(flat)) and len(set(flat)) == 1:
        out["note"] = NOTE_FLAT
    return out


def cell_detail(cells: dict, terrain: dict, layer: int, bin: int) -> dict | None:
    """Per-tensor shares of one (layer, bin) cell, or None for an unknown cell."""
    layers = terrain.get("layers") or []
    B = terrain.get("bins") or 0
    if layer not in layers or not 0 <= bin < B:
        return None
    rows = (cells.get("rows") or {}).get(str(layer))
    if not rows:
        return None
    edges = bin_edges(int(terrain["hidden"]), int(B))
    vals = [float(r["bins"][bin]) for r in rows]
    tot = sum(vals)
    shares = [v / tot for v in vals] if tot > 0 else [1 / len(rows)] * len(rows)
    tensors = [{"name": r["name"], "role": r["role"], "share": sh} for r, sh in zip(rows, shares)]
    tensors.sort(key=lambda t: (-t["share"], t["name"]))
    return {"layer": layer, "bin": bin, "channels": [int(edges[bin]), int(edges[bin + 1])],
            "height": terrain["heights"][layers.index(layer)][bin], "tensors": tensors}


def terrain_diff(a: dict, b: dict) -> dict:
    """Raw b-a difference of two terrain payloads, or why they are not comparable."""
    for name, t in (("a", a), ("b", b)):
        if not t.get("heights"):
            return {"comparable": False, "reason": str(t.get("note") or f"no terrain for {name}")}
    for key, label in (("hidden", "hidden size"), ("bins", "bins"), ("layers", "layers")):
        va, vb = a.get(key), b.get(key)
        if key == "layers":
            va, vb = [int(x) for x in va], [int(x) for x in vb]
        else:
            va, vb = int(va), int(vb)
        if va != vb:
            sa, sb = (json.dumps(va), json.dumps(vb)) if key == "layers" else (va, vb)
            return {"comparable": False, "reason": f"{label} differ: {sa} vs {sb}" if key == "layers"
                    else f"{label} differs: {sa} vs {sb}"}
    d = np.asarray(b["heights"], dtype=float) - np.asarray(a["heights"], dtype=float)
    layers, B, H = [int(x) for x in a["layers"]], int(a["bins"]), int(a["hidden"])
    order = np.argsort(-np.abs(d).ravel(), kind="stable")[:5]
    top = []
    for k in order:
        i, j = divmod(int(k), d.shape[1])
        top.append({"layer": layers[i], "bin": j, "channels": [j * H // B, (j + 1) * H // B],
                    "diff": float(d[i, j])})
    return {"comparable": True, "layers": layers, "bins": B, "hidden": H, "diff": d.tolist(),
            "mean_abs": float(np.abs(d).mean()), "max_abs": float(np.abs(d).max()), "top": top}
