"""Explain a terrain in plain words: what it is, why it looks the way it does, what stands out.

Pure: works from the cached terrain payload, header rows and config, and never reads tensors.
Every claim is a measurement of this model or is taken from explain.FEATURES (the reference).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from model_viz.explain import FEATURES, NK, PL
from model_viz.fingerprint import classify
from model_viz.terrain import counted_tensors

EDGE_PCT = 8.0          # first/last layer vs the model median
OUTLIER_PCT = 8.0       # any other layer
GROUP_PCT = 5.0         # layer kinds vs each other
GROUP_PCT_CONSISTENT = 2.0   # smaller group differences count only when consistent
GROUP_CONSISTENCY = 0.8      # share of the group on one side of the other group's median
TREND_PCT = 10.0        # depth trend over the full depth
NORM_RATIO = 3.0        # max/min of the per-layer median norm gain
RUN_PCT = 3.0           # neighbours of an edge layer that lean the same way
MAX_NOTABLE = 8
MAX_HEADLINE = 110
# Gemma 1-3 and RecurrentGemma RMSNorm multiply by (1 + w): stored norm weights are offsets
# from 1 (transformers: weight initialised to zeros, output * (1.0 + weight)). Gemma 3n and
# Gemma 4 went back to a direct gain (weight initialised to ones, output * weight).
OFFSET_TYPES = re.compile(r"^(gemma|gemma2|gemma3|recurrent_gemma)(_text)?$")
_SUB = ("text_config", "llm_config", "language_config")


def load_raw_config(path) -> dict | None:
    """The unnormalized config.json beside a safetensors file (bounded read), else None."""
    from model_viz.catalog import _read_config_json
    p = Path(path)
    return None if p.suffix == ".gguf" else _read_config_json(p)


# ---------------------------------------------------------------- helpers

def _pct(d: float) -> float:
    return (10.0 ** d - 1.0) * 100.0


def _p(x: float) -> str:
    x = abs(x)
    return f"{x:.0f}%" if x >= 10 else f"{x:.1f}%"


def _sp(x: float) -> str:
    """Signed percent: +22% / -3.4%."""
    return f"{x:+.0f}%" if abs(x) >= 10 else f"{x:+.1f}%"


def _x(r: float) -> str:
    return f"{r:.0f}x" if r >= 10 else f"{r:.1f}x"


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _runs(layers: list[int]) -> str:
    ls = sorted(layers)
    if not ls:
        return "no layers"
    if len(ls) == 1:
        return f"layer {ls[0]}"
    if ls[-1] - ls[0] + 1 == len(ls):
        return f"layers {ls[0]}-{ls[-1]}"
    step = ls[1] - ls[0]
    if len(ls) >= 3 and all(b - a == step for a, b in zip(ls, ls[1:])):
        return f"every {_ordinal(step)} layer, {ls[0]}-{ls[-1]}"
    head = ", ".join(str(v) for v in ls[:6])
    return f"layers {head}" + (f" and {len(ls) - 6} more" if len(ls) > 6 else "")


def _clip(s: str) -> str:
    return s if len(s) <= MAX_HEADLINE else s[:MAX_HEADLINE - 1].rstrip() + "…"


def _flat_config(raw: dict | None) -> dict:
    out = dict(raw or {})
    for k in _SUB:
        if isinstance(out.get(k), dict):
            out.update({kk: vv for kk, vv in out[k].items() if vv is not None})
    return out


def _per_layer(cfg: dict, key: str, L: int):
    v = cfg.get(key)
    return v[L] if isinstance(v, list) and 0 <= L < len(v) else None


def _rank(v: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float)


# ---------------------------------------------------------------- per-layer kinds

def _layer_tensors(rows, hidden: int) -> dict[int, list[tuple[str, str, tuple]]]:
    counted = set(counted_tensors(rows, hidden)) if hidden else set()
    out: dict[int, list] = {}
    for n, d, s in rows:
        if n in counted:
            layer = classify(n)[0]
            if layer is not None:
                out.setdefault(int(layer), []).append((n, d, tuple(s)))
    return out


def _mlp_from_config(cfg: dict, L: int) -> str | None:
    t = _per_layer(cfg, "mlp_layer_types", L)
    if t in ("dense", "sparse", "moe"):
        return "dense" if t == "dense" else "moe"
    only = cfg.get("mlp_only_layers")
    if isinstance(only, list) and L in only:
        return "dense"
    k = cfg.get("first_k_dense_replace")
    if isinstance(k, int) and L < k:
        return "dense"
    n_exp = next((cfg[x] for x in ("num_experts", "n_routed_experts", "num_local_experts")
                  if isinstance(cfg.get(x), int)), None)
    if n_exp and n_exp > 1:
        freq = cfg.get("moe_layer_freq", cfg.get("decoder_sparse_step", 1))
        if isinstance(freq, list):
            return "moe" if _per_layer(cfg, "moe_layer_freq", L) else "dense"
        if isinstance(freq, int) and freq > 1:
            return "moe" if (L + 1) % freq == 0 else "dense"
        return "moe"
    return None


def _kind(L: int, tensors: list, cfg: dict) -> dict:
    names = [n.lower() for n, _, _ in tensors]
    routed = [n for n in names if "expert" in n.replace("shared_expert", "")]
    mlp_t = [n for n in names if re.search(r"mlp|ffn|gate_proj|up_proj|down_proj", n)
             and "attn" not in n and "attention" not in n]
    if routed:
        mlp = "moe"
    elif mlp_t:
        mlp = "dense"
    else:
        mlp = _mlp_from_config(cfg, L) if not tensors else None
        if mlp is None and not tensors:
            mlp = _mlp_from_config(cfg, L)
    lt = _per_layer(cfg, "layer_types", L)
    att = {"full_attention": "full", "sliding_attention": "sliding",
           "linear_attention": "linear"}.get(lt) if isinstance(lt, str) else None
    if att is None and any(re.search(r"linear_attn|delta|ssm|mamba", n) for n in names):
        att = "linear"
    heads = _per_layer(cfg, "num_attention_heads_per_layer", L)
    heads = int(heads) if isinstance(heads, int) and not isinstance(heads, bool) else None
    elems: Counter = Counter()
    for _, d, s in tensors:
        if len(s) >= 2:
            elems[d] += math.prod(s)
    storage = elems.most_common(1)[0][0] if elems else None
    return {"mlp": mlp, "attention": att, "heads": heads, "storage": storage}


# ---------------------------------------------------------------- notables

def _note(kind, layers, channels, value, headline, meaning, confidence, guide, strength) -> dict:
    return {"kind": kind, "layers": [int(v) for v in layers],
            "channels": [int(channels[0]), int(channels[1])] if channels else None,
            "value": float(value), "headline": _clip(headline), "meaning": meaning,
            "confidence": confidence, "guide": guide, "_s": float(strength)}


_LABEL = {"dense": "dense-MLP", "moe": "MoE", "full": "full-attention",
          "sliding": "sliding-attention", "linear": "linear-attention"}


def _group_notables(layers: list[dict], cfg: dict, config: dict | None) -> list[dict]:
    out = []
    for dim in ("mlp", "attention", "storage"):
        groups: dict[str, list[dict]] = {}
        for r in layers:
            v = r["kind"][dim]
            if v:
                groups.setdefault(v, []).append(r)
        if len(groups) < 2:
            continue
        med = {g: float(np.median([r["level_log10"] for r in rs])) for g, rs in groups.items()}
        base = max(groups, key=lambda g: (len(groups[g]), g))
        for g in sorted(groups, key=lambda g: (len(groups[g]), g)):
            if g == base:
                continue
            d = med[g] - med[base]
            pct = _pct(d)
            n, nb = len(groups[g]), len(groups[base])
            if abs(pct) < GROUP_PCT:
                # In a flat model a smaller difference still matters when it is consistent:
                # nearly every layer of the group sits on the same side of the other group's median.
                side = sum(1 for r in groups[g] if (r["level_log10"] - med[base]) * d > 0)
                if not (abs(pct) >= GROUP_PCT_CONSISTENT and n >= 3 and side >= GROUP_CONSISTENCY * n):
                    continue
            ls = [r["layer"] for r in groups[g]]
            lab = (lambda v: _LABEL.get(v, v))
            if dim == "storage":
                sub = f"{g}-stored layer" + ("" if n == 1 else "s")
                subj = (f"The {n} {sub} ({_runs(ls)})" if n > 1 else f"The one {sub} ({ls[0]})")
                obj = f"the {nb} {base}-stored layers"
            else:
                sub = f"{lab(g)} layer" + ("" if n == 1 else "s")
                subj = (f"The {n} {sub} ({_runs(ls)[len('layers '):]})" if n > 1
                        else f"The one {sub} ({ls[0]})")
                if n > 1 and len(ls) > 0:
                    subj = f"The {n} {sub} ({_runs(ls)})"
                obj = f"the {nb} {lab(base)} layers"
            head = f"{subj} sit {_p(pct)} {'lower' if pct < 0 else 'higher'} than {obj}"
            if n == 1:
                head = head.replace(" sit ", " sits ")
            meaning, conf = _group_meaning(dim, g, base, pct, cfg, config)
            out.append(_note("group_difference", ls, None, pct, head, meaning, conf, "level", abs(d)))
    return out


def _group_meaning(dim, g, base, pct, cfg, config) -> tuple[str, str]:
    c = config or {}
    if dim == "mlp" and {g, base} == {"dense", "moe"}:
        wide, ne = c.get("intermediate_size") or cfg.get("intermediate_size"), c.get("num_experts")
        narrow = c.get("moe_intermediate_size") or cfg.get("moe_intermediate_size")
        shape = (f" (dense intermediate size {wide}, versus {ne} experts of width {narrow})"
                 if wide and ne and narrow else "")
        lower_dense = (g == "dense") == (pct < 0)
        if lower_dense:
            return ("A dense layer has one wide MLP where a mixture-of-experts layer splits the work "
                    f"into many narrower experts{shape}. Wider matrices are usually initialised with "
                    "smaller values (scale about 1/sqrt(width)), so a lower level for the wider "
                    "layer is consistent with that. This is a measurement of weight size, not of "
                    "quality.", PL)
        return ("A dense layer and a mixture-of-experts layer are built differently"
                f"{shape}; here the dense layer is the larger one, and no standard reason for that "
                "is known. This is a measurement of weight size, not of quality.", NK)
    if dim == "attention":
        return ("Full-attention and sliding-window layers read different amounts of context; no "
                "published result ties that to weight size, so the cause is not known.", NK)
    if dim == "storage":
        return (f"Layers stored as {g} differ in level from those stored as {base} (measured after "
                "decoding to numbers). A quantizer often leaves some layers unquantized, which "
                "usually means those layers are treated differently, but whether storage format "
                "moves the measured level is not known.", NK)
    return ("These layer types differ in measured weight size; the cause is not known.", NK)


def _edge_run(layers: list[dict], i: int, step: int, sign: float) -> list[int]:
    run = [layers[i]["layer"]]
    j = i + step
    while 0 <= j < len(layers):
        r = layers[j]["rel_pct"]
        if r * sign > 0 and abs(r) >= RUN_PCT:
            run.append(layers[j]["layer"])
            j += step
        else:
            break
    return sorted(run)


def _level_notables(layers: list[dict]) -> list[dict]:
    out = []
    if not layers:
        return out
    n = len(layers)
    shown: set[int] = set()
    kinds = lambda r: r["kind"]  # noqa: E731
    majority = {d: Counter(r["kind"][d] for r in layers if r["kind"][d]).most_common(1)
                for d in ("mlp", "attention", "storage")}
    for pos, edge in (("first", 0), ("last", n - 1)):
        if n == 1 and pos == "last":
            break
        r = layers[edge]
        if abs(r["rel_pct"]) < EDGE_PCT:
            continue
        shown.add(edge)
        sign = 1.0 if r["rel_pct"] > 0 else -1.0
        run = _edge_run(layers, edge, 1 if edge == 0 else -1, sign) if n > 1 else [r["layer"]]
        shown.update(i for i, x in enumerate(layers) if x["layer"] in run)
        word = "smaller" if sign < 0 else "larger"
        head = f"Layer {r['layer']}'s weights are {_p(r['rel_pct'])} {word} than the typical layer"
        parts, conf = [], NK
        k = kinds(r)
        for dim, lab in (("mlp", "MLP type"), ("attention", "attention type")):
            maj = majority[dim][0][0] if majority[dim] else None
            if k[dim] and maj and k[dim] != maj and sum(1 for x in layers if x["kind"][dim] == k[dim]) <= 2:
                parts.append(f"Layer {r['layer']} has a different {lab} ({_LABEL.get(k[dim], k[dim])}) "
                             f"from most layers ({_LABEL.get(maj, maj)}).")
                if dim == "mlp" and k[dim] == "dense" and sign < 0:
                    parts.append("A dense MLP is one wide matrix, and wider matrices are usually "
                                 "initialised with smaller values (scale about 1/sqrt(width)); "
                                 "that is consistent with a lower level.")
                    conf = PL
        st = k["storage"]
        smaj = majority["storage"][0][0] if majority["storage"] else None
        if st and smaj and st != smaj:
            pos_i = edge
            lo_i = hi_i = pos_i
            while lo_i > 0 and layers[lo_i - 1]["kind"]["storage"] == st:
                lo_i -= 1
            while hi_i < n - 1 and layers[hi_i + 1]["kind"]["storage"] == st:
                hi_i += 1
            seg = f"layers {layers[lo_i]['layer']}-{layers[hi_i]['layer']}" if hi_i > lo_i else f"layer {r['layer']}"
            note = f"{seg.capitalize()} {'are' if hi_i > lo_i else 'is'} stored as {st}, where most layers are {smaj}."
            if len(run) > 1 and min(run) > layers[lo_i]["layer"] and max(run) <= layers[hi_i]["layer"]:
                note += (f" The level change starts at layer {min(run)}, so it does not line up "
                         "exactly with that storage boundary.")
            parts.append(note)
        if len(run) > 1:
            parts.append(f"Neighbouring layers lean the same way, usually more weakly ({_runs(run)}).")
        parts.append("Weight size is set by the training recipe, so a different edge layer is a "
                     "fact about this model, not a verdict on its quality; the cause is not known "
                     "unless stated above.")
        out.append(_note("edge_layer", run, None, r["rel_pct"], head, " ".join(parts), conf,
                         "level", abs(math.log10(max(1 + r["rel_pct"] / 100, 1e-9)))))
    # other outliers, merged into runs of consecutive layers
    idx = [i for i, r in enumerate(layers) if i not in shown and abs(r["rel_pct"]) >= OUTLIER_PCT]
    groups: list[list[int]] = []
    for i in idx:
        if groups and i == groups[-1][-1] + 1 and layers[i]["rel_pct"] * layers[groups[-1][-1]]["rel_pct"] > 0:
            groups[-1].append(i)
        else:
            groups.append([i])
    for g in groups[:3]:
        rs = [layers[i] for i in g]
        top = max(rs, key=lambda r: abs(r["rel_pct"]))
        word = "smaller" if top["rel_pct"] < 0 else "larger"
        ls = [r["layer"] for r in rs]
        head = (f"Layer {top['layer']}'s weights are {_p(top['rel_pct'])} {word} than the typical layer"
                if len(ls) == 1 else
                f"{_runs(ls).capitalize()} are up to {_p(top['rel_pct'])} {word} than the typical layer")
        ctx = ""
        i0 = g[0]
        if i0 > 0:
            for dim, lab in (("mlp", "MLP type"), ("attention", "attention type"), ("storage", "storage format")):
                a, b = layers[i0 - 1]["kind"][dim], layers[i0]["kind"][dim]
                if a and b and a != b:
                    ctx += (f" Layer {layers[i0]['layer']} is the first layer after a change of {lab} "
                            f"({a} to {b}), which may be related.")
                    break
        out.append(_note("level_outlier", ls, None, top["rel_pct"], head,
                         "A layer that departs from its neighbours is worth a look in the config "
                         "(different block type, width or storage); otherwise the cause is not known."
                         f"{ctx} Weight size says nothing about quality by itself.", NK, "level",
                         abs(math.log10(max(1 + top["rel_pct"] / 100, 1e-9)))))
    return out


def _turns(g: np.ndarray, ls: list[int]) -> tuple[list[str], list[int]]:
    """Rise/dip path through the turning points of the (smoothed) gains, e.g. 'rise 15x to layer 8'."""
    n = len(g)
    w = 5
    sm = np.array([np.median(g[max(0, i - w // 2): i + w // 2 + 1]) for i in range(n)])
    pts = [0]
    for i in range(1, n):
        last = pts[-1]
        r = sm[i] / sm[last]
        if len(pts) >= 2 and (sm[last] - sm[pts[-2]]) * (sm[i] - sm[last]) > 0:
            pts[-1] = i if abs(math.log(sm[i] / sm[pts[-2]])) > abs(math.log(sm[last] / sm[pts[-2]])) else last
        elif max(r, 1 / r) >= 2.0:
            pts.append(i)
    out = []
    for a, b in zip(pts, pts[1:]):
        r = sm[b] / sm[a]
        out.append(f"{'rise' if r > 1 else 'dip'} {_x(max(r, 1 / r))} to layer {ls[b]}")
    if not out:
        return [], []
    return [f"from {g[0]:.3g} at layer {ls[0]}: " + ", then ".join(out)], [ls[i] for i in pts]


def _norm_notable(layers: list[dict], offset: int, multi: bool) -> dict | None:
    pts = [(r["layer"], r["norm_gain"]) for r in layers if r["norm_gain"] and r["norm_gain"] > 0]
    if len(pts) < 3:
        return None
    ls, g = zip(*pts)
    g = np.asarray(g, float)
    lo, hi = int(np.argmin(g)), int(np.argmax(g))
    ratio = g[hi] / g[lo]
    if ratio < NORM_RATIO:
        return None
    rho = float(np.corrcoef(_rank(g), np.arange(len(g)))[0, 1])
    grow = lo < hi
    if abs(rho) >= 0.8:
        head = (f"Norm gains {'grow' if rho > 0 else 'shrink'} {_x(ratio)} from layer {ls[lo]} to "
                f"layer {ls[hi]}" if grow == (rho > 0) else
                f"Norm gains {'grow' if rho > 0 else 'shrink'} steadily by {_x(ratio)} across depth")
        steady = True
        turn_layers = None
    else:
        path, turn_layers = _turns(g, list(ls))
        head = "Norm gains " + ", ".join(path) if path else (
            f"Norm gains swing {_x(ratio)} between layers, from {g[lo]:.3g} at {ls[lo]} to {g[hi]:.3g} at {ls[hi]}")
        steady = False
    parts = ["The norm gain is the factor each block multiplies its normalised input by."]
    if steady and rho > 0:
        parts.append("In pre-norm transformers the residual stream tends to grow with depth, so later "
                     "blocks work on a larger signal; rising gains are consistent with that, but this "
                     "terrain measures weights, not the stream itself.")
        conf = PL
    elif steady:
        parts.append("Falling gains with depth have no standard explanation in the reference; whether "
                     "they matter is not known.")
        conf = NK
    else:
        parts.append("The gains do not follow a smooth trend, and what that means is not known.")
        conf = NK
    if offset:
        parts.append("This family stores norm weights as an offset from 1, so the gain shown is "
                     "approximated as 1 + the RMS of the stored values.")
    if multi:
        parts.append("Each layer's value is averaged over its several norm tensors.")
    return _note("norm_trend", turn_layers or ([ls[lo], ls[hi]] if lo != hi else [ls[lo]]), None, ratio, head,
                 " ".join(parts), conf, "depth", math.log10(ratio))


def _ridge_notables(summary: dict, layers_by_kind: dict) -> list[dict]:
    out = []
    wr = summary.get("ridges") or []
    for r in wr:
        h = float(r["height"])
        a, b = r["channels"]
        roles = sorted((r.get("roles") or {}).items(), key=lambda kv: -kv[1])
        carried = (" Most of it comes from " + ", ".join(f"{k} ({v * 100:.0f}%)" for k, v in roles[:2]) + "."
                   if roles else "")
        where = f" Strongest in layers {', '.join(str(v) for v in r['layers'])}." if r.get("layers") else ""
        f = FEATURES["ridges"]
        out.append(_note("ridge", r.get("layers") or [], (a, b), _pct(h),
                         f"Channels {a}-{b} carry {_p(_pct(h))} larger weights than a typical channel",
                         f"A narrow band of hidden channels stands above the rest of each layer.{carried}{where} "
                         f"{f['may_mean']} {f['not_mean']}", f["label"], "ridges", h))
    for r in summary.get("norm_ridges") or []:
        h = float(r["height"])
        a, b = r["channels"]
        f = FEATURES["norms"]
        overlap = any(max(a, w["channels"][0]) < min(b, w["channels"][1]) for w in wr)
        extra = (" It overlaps a weight ridge, which is stronger evidence of an outlier dimension "
                 "than either alone." if overlap else "")
        out.append(_note("norm_ridge", [], (a, b), _pct(h),
                         f"Norm gains at channels {a}-{b} are {_p(_pct(h))} above the layer's typical gain",
                         f"These channels get a larger scale in the normalisation weights in the median "
                         f"layer.{extra} {f['may_mean']} {f['not_mean']}", f["label"], "norms", h))
    return out


def _step_notables(summary: dict, by_layer: dict[int, dict]) -> list[dict]:
    out = []
    for s in summary.get("steps") or []:
        a, b, j = int(s["after_layer"]), int(s["before_layer"]), float(s["jump"])
        changes = []
        ka, kb = by_layer.get(a, {}).get("kind", {}), by_layer.get(b, {}).get("kind", {})
        for dim in ("mlp", "attention", "storage"):
            if ka.get(dim) and kb.get(dim) and ka[dim] != kb[dim]:
                changes.append(f"{dim} {ka[dim]} -> {kb[dim]}")
        note = (f" The layer kind changes there ({'; '.join(changes)})." if changes else
                " Nothing in the config or tensor storage explains it.")
        out.append(_note("step", [a, b], None, _pct(j),
                         f"Weights jump {_p(_pct(j))} {'up' if j > 0 else 'down'} between layer {a} and layer {b}",
                         f"A sudden change between neighbouring layers.{note} {FEATURES['steps']['may_mean']} "
                         "It says nothing about quality; the reference has no published result linking steps to capability.",
                         FEATURES["steps"]["label"], "steps", abs(j)))
    return out


# ---------------------------------------------------------------- main

RIDGE_LAYER_THRESHOLD = 0.15   # decades above the layer's own median; the same cut the ridge summary uses


def _chan(c0: int, c1: int) -> str:
    return f"channel {c0}" if c0 == c1 else f"channels {c0}\u2013{c1}"


def _channels(j0: int, j1: int, hidden: int, bins: int) -> tuple[int, int]:
    """First and last channel (inclusive) of bins j0..j1, with the terrain's bin edges."""
    return (j0 * hidden) // bins, max((j0 * hidden) // bins, ((j1 + 1) * hidden) // bins - 1)


def shape_readout(terrain: dict) -> dict | None:
    """This terrain's shape in plain numbers, so the picture can be tied to measured facts.

    Pure measurement of the cached terrain, no tensors read. Each line is
    ``{"kind", "text", "may_mean", "label", "guide"}``: ``text`` is the measurement of THIS model and
    ``may_mean``/``label``/``guide`` come from explain.FEATURES (the reference), so nothing here is a claim the
    reference does not make. Returns None when there is no terrain."""
    heights = terrain.get("heights") or []
    ids = [int(v) for v in terrain.get("layers") or []]
    if not heights or not ids:
        return None
    h = np.asarray(heights, float)
    L, B = h.shape
    hidden = int(terrain.get("hidden") or B)
    summary = terrain.get("summary") or {}
    m = float(np.median(h))
    row_med = np.median(h, axis=1)
    lines: list[dict] = []

    def add(kind: str, text: str, feature: str | None, meaning: bool = True) -> None:
        """A measurement; the reference's reading and label ride along only when they apply to it."""
        f = FEATURES.get(feature) if feature and meaning else None
        lines.append({"kind": kind, "text": text, "may_mean": f["may_mean"] if f else "",
                      "label": f["label"] if f else "", "guide": feature or ""})

    depth = None
    depth_meaning = False
    if L >= 6:
        parts = []
        for name, idx in zip(("early", "middle", "late"), np.array_split(np.arange(L), 3)):
            parts.append({"name": name, "layers": [ids[int(idx[0])], ids[int(idx[-1])]],
                          "rel_pct": _pct(float(np.median(row_med[idx])) - m)})
        hi = max(parts, key=lambda p: p["rel_pct"])
        lo = min(parts, key=lambda p: p["rel_pct"])
        gap = hi["rel_pct"] - lo["rel_pct"]
        depth = {"parts": parts, "highest": hi["name"], "lowest": lo["name"], "gap_pct": gap}
        if gap < 3.0:
            txt = ("Weight size is almost the same through the depth: the early, middle and late thirds of the "
                   f"layers are within {_p(gap)} of each other.")
        else:
            txt = (f"The {hi['name']} layers (layers {hi['layers'][0]}\u2013{hi['layers'][1]}) have the largest weights "
                   f"({_sp(hi['rel_pct'])} against the model's median layer) and the {lo['name']} layers "
                   f"(layers {lo['layers'][0]}\u2013{lo['layers'][1]}) the smallest ({_sp(lo['rel_pct'])}).")
        # the reference's reading (later layers write into a larger residual stream) fits only a larger late third
        depth_meaning = gap >= 3.0 and hi["name"] == "late"
        add("depth_thirds", txt, "depth", meaning=depth_meaning)
    trend = summary.get("depth_trend")
    if isinstance(trend, (int, float)) and L > 1:
        t = _pct(float(trend))
        add("depth_trend", (f"Fitted from the first layer to the last, weight size {'grows' if t > 0 else 'shrinks'} "
                            f"by {_p(t)}." if abs(t) >= TREND_PCT else
                            f"No clear trend with depth: the fitted change from the first layer to the last is {_sp(t)}."),
            "depth", meaning=t >= TREND_PCT and not depth_meaning)   # the same reading is not printed twice
    i, j = np.unravel_index(int(np.argmax(h)), h.shape)
    lo_c, hi_c = _channels(int(j), int(j), hidden, B)
    times = 10.0 ** float(h[i, j] - m)
    peak = {"layer": ids[int(i)], "channels": [lo_c, hi_c], "times_median": times}
    add("peak", f"The tallest point is layer {ids[int(i)]}, {_chan(lo_c, hi_c)}: {_x(times)} the model's median RMS.",
        None)
    ridges = []
    for r in (summary.get("ridges") or [])[:3]:
        try:
            a_, b_ = int(r["bins"][0]), int(r["bins"][1])
            ex = np.median(h[:, a_:b_ + 1], axis=1) - row_med
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        n_in = int((ex >= RIDGE_LAYER_THRESHOLD).sum())
        c0, c1 = _channels(a_, b_, hidden, B)
        height = float(r.get("height") or 0.0)
        ridges.append({"channels": [c0, c1], "layers_present": n_in, "of": L, "times_layer_median": 10.0 ** height})
        add("ridge", f"{_chan(c0, c1).capitalize()} stand{'s' if c0 == c1 else ''} {_x(10.0 ** height)} above their layer's typical "
                     f"weight size, and do{'es' if c0 == c1 else ''} so in {n_in} of {L} layers: a ridge.", "ridges")
    if not ridges:
        add("ridge", "No band of channels stands out across the layers: the surface is smooth in the channel "
                     f"direction (no run of channels is more than {_x(10.0 ** RIDGE_LAYER_THRESHOLD)} its layer's typical size).",
            "ridges")
    st = (summary.get("steps") or [None])[0]
    if st:
        jump = _pct(float(st["jump"]))
        add("step", f"The level jumps {'up' if jump > 0 else 'down'} by {_p(jump)} between layer {st['after_layer']} and "
                    f"layer {st['before_layer']}.", "steps")
    rough = summary.get("roughness")
    if isinstance(rough, (int, float)):
        add("roughness", f"Within a layer, cells typically sit about {_p(_pct(float(rough)))} (one standard deviation) "
                         "from that layer's median.", "roughness")
    trend_pct = _pct(float(trend)) if isinstance(trend, (int, float)) and L > 1 else None
    return {"depth": depth, "peak": peak, "ridges": ridges, "lines": lines, "trend_pct": trend_pct}


def explain_terrain(terrain: dict, config: dict | None, rows: list[tuple[str, str, tuple]],
                    raw_config: dict | None) -> dict:
    heights = terrain.get("heights") or []
    ids = [int(v) for v in terrain.get("layers") or []]
    if not heights or not ids:
        note = terrain.get("note") or "No terrain to explain."
        return {"overview": {"what": str(note), "reading": "", "why_flat": ""}, "scale": None,
                "layers": [], "kinds_legend": {"mlp": [], "attention": [], "storage": []},
                "notable": [], "norm_offset": 0, "shape": None}
    h = np.asarray(heights, float)
    L, B = h.shape
    hidden = int(terrain.get("hidden") or 0)
    cfg = _flat_config(raw_config)
    mtype = str((config or {}).get("model_type") or cfg.get("model_type") or "").lower()
    offset = 1 if OFFSET_TYPES.match(mtype) else 0
    m = float(np.median(h))
    summary = terrain.get("summary") or {}
    by_layer_t = _layer_tensors(rows or [], hidden)
    norms = terrain.get("norms") or []
    layers = []
    for i, lid in enumerate(ids):
        lvl = float(np.median(h[i]))
        p10, p90 = np.percentile(h[i], [10, 90])
        nrow = norms[i] if i < len(norms) else None
        gain = None
        if nrow:
            gain = float(np.median(10.0 ** np.asarray(nrow, float)))
            gain = gain + offset if offset else gain
        layers.append({"layer": lid, "level_log10": lvl, "rel_pct": _pct(lvl - m),
                       "band_pct": [_pct(float(p10) - m), _pct(float(p90) - m)],
                       "norm_gain": gain, "kind": _kind(lid, by_layer_t.get(lid, []), cfg), "tags": []})
    legend = {"mlp": [v for v in ("dense", "moe") if any(r["kind"]["mlp"] == v for r in layers)],
              "attention": [v for v in ("full", "sliding", "linear")
                            if any(r["kind"]["attention"] == v for r in layers)],
              "storage": [d for d, _ in Counter(r["kind"]["storage"] for r in layers
                                                if r["kind"]["storage"]).most_common()]}
    for r in layers:
        k = r["kind"]
        if len(legend["mlp"]) > 1 and k["mlp"]:
            r["tags"].append("dense MLP" if k["mlp"] == "dense" else "MoE MLP")
        if len(legend["attention"]) > 1 and k["attention"]:
            r["tags"].append(f"{k['attention']} attention")
        if len(legend["storage"]) > 1 and k["storage"]:
            r["tags"].append(f"{k['storage']} experts" if k["mlp"] == "moe" else f"{k['storage']} weights")

    p1, p99 = (float(v) for v in np.percentile(h, [1, 99]))
    scale = {"median_log10": m, "median_rms": 10.0 ** m, "spread_pct": [_pct(p1 - m), _pct(p99 - m)]}
    multi = sum(1 for n, _, sh in rows or [] if len(sh) == 1 and classify(n)[0] == ids[0]
                and "norm" in n and n.endswith("weight") and "q_norm" not in n and "k_norm" not in n) > 1

    notes = _level_notables(layers)
    notes += _group_notables(layers, cfg, config)
    if abs(_pct(float(summary.get("depth_trend") or 0.0))) >= TREND_PCT and L > 1:
        t = float(summary["depth_trend"])
        notes.append(_note("depth_trend", [ids[0], ids[-1]], None, _pct(t),
                           f"Weights {'grow' if t > 0 else 'shrink'} {_p(_pct(t))} from the first layer to the last",
                           f"A straight-line fit of layer level against depth, which one odd layer can tilt. "
                           f"{FEATURES['depth']['may_mean']} {FEATURES['depth']['not_mean']}",
                           FEATURES["depth"]["label"], "depth", abs(t)))
    nn = _norm_notable(layers, offset, multi)
    if nn:
        notes.append(nn)
    notes += _ridge_notables(summary, {})
    notes += _step_notables(summary, {r["layer"]: r for r in layers})
    notes.sort(key=lambda n: -n["_s"])
    notes = notes[:MAX_NOTABLE]
    worst = max(abs(r["rel_pct"]) for r in layers)
    if not notes:
        notes = [_note("flat", [], None, worst,
                       f"All {L} layers are within +-{_p(worst)} of each other",
                       "Nothing stands out: no layer, layer type, depth trend, channel band or norm trend "
                       "crosses its threshold. Weight size is set by the training recipe, so a flat "
                       "terrain is normal, and it says nothing about quality.", PL, "level", 0.0)]
    for n in notes:
        n.pop("_s", None)

    spread = (f"the middle 98% of cells span {_pct(p1 - m):+.0f}% to {_pct(p99 - m):+.0f}% of that")
    overview = {
        "what": (f"A map of weight size: each row is one of the {L} layers, each column a slice of the "
                 f"{hidden} hidden channels ({B} bins), and height is log10 of the RMS of that slice's weights."),
        "reading": (f"Higher means larger weights; each +1 on the height axis is 10x. The typical cell is "
                    f"{10.0 ** m:.3g} RMS (log10 {m:.2f}); {spread}."),
    }
    if worst < EDGE_PCT:
        overview["why_flat"] = (
            f"It looks flat because it is: every layer's median is within +-{_p(worst)} of the model's. "
            "Weight scale is set by the training recipe (initialisation, weight decay, normalisation), so "
            "it is usually nearly uniform across depth, and flat is the normal case.")
    else:
        top = next((n for n in notes if n["kind"] in ("edge_layer", "level_outlier")), notes[0])
        mid = sorted(abs(r["rel_pct"]) for r in layers)[len(layers) // 2]
        overview["why_flat"] = (
            f"Most layers are nearly uniform (the median layer is within {_p(mid)} of the model's), because "
            "weight scale is set by the training recipe (initialisation, weight decay, normalisation). "
            f"The relief comes from a few exceptions: {top['headline'][0].lower() + top['headline'][1:]}.")
    if any(r["norm_gain"] for r in layers):
        g = [r["norm_gain"] for r in layers if r["norm_gain"]]
        overview["reading"] += (f" Norm gains (thin band) range from {min(g):.3g} to {max(g):.3g} "
                                "in per-layer median"
                                + (" (effective gain 1 + w for this family)." if offset else "."))
    gains = [r["norm_gain"] for r in layers if r["norm_gain"]]
    if gains and float(np.median(gains)) > 30 * 10.0 ** m:
        overview["reading"] += (f" The norm band sits far above the weight surface because gains are scale "
                                f"factors (here about {float(np.median(gains)):.3g}), not weights "
                                f"(here about {10.0 ** m:.3g}); the two are not on one physical scale.")
    return {"overview": overview, "scale": scale, "layers": layers, "kinds_legend": legend,
            "notable": notes, "norm_offset": offset, "shape": shape_readout(terrain)}
