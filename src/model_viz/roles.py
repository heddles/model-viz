"""Plain-language explanations for what a viewer is looking at.

Pure functions, no I/O. The inspect endpoint attaches their output to its JSON so the
viewer can say what a tensor is, how to read its picture, and what a detected pattern
may mean. Every interpretive claim carries one confidence label from
``model_viz.explain.LABELS``.

``config`` everywhere is the normalized model config from ``model_viz.catalog.model_config``
(or None when the model has none). Its keys, each optional (absent or None when unknown):
    model_type: str, architectures: list[str], hidden_size: int, num_layers: int,
    num_heads: int, num_kv_heads: int, head_dim: int, intermediate_size: int,
    moe_intermediate_size: int, num_experts: int, experts_per_tok: int,
    vocab_size: int, quant_method: str

Convention: rows are output features (shape[0]); columns are input features (the product of
the other dimensions). The inspect layer transposes GGUF so the same holds there.

Interpretive claims follow goal/reference/interpretation.md or textbook transformer facts.
Where the reference is silent the label is "not known".
"""

from __future__ import annotations

import re
from typing import Any

from model_viz.explain import FEATURES, NK, PL, WE

_WRITES = "writes into the residual stream"

# ---------------------------------------------------------------- name parsing

_AUX = ("weight_scale_2", "weight_scale", "weight_global_scale", "input_scale", "input_global_scale",
        "weight_scale_inv", "scale_inv", "scales", "qzeros", "g_idx", "zeros", "weight_shape")
_PACKED = ("weight_packed", "qweight")
_LAYER_RX = re.compile(r"(?:^|\.)(?:layers|blk|blocks|h)\.(\d+)(?:\.|$)")
_EXPERT_RX = re.compile(r"experts\.(\d+)\.")


def _part_of(base: str) -> str | None:
    """gate | up | down | gate_up from an MLP-ish name."""
    for part, toks in (("gate_up", ("gate_up_proj",)), ("gate", ("gate_proj", "ffn_gate", ".w1")),
                       ("up", ("up_proj", "ffn_up", ".w3")), ("down", ("down_proj", "ffn_down", ".w2"))):
        if any(t in base for t in toks):
            return part
    return None


def _parse(name: str) -> dict[str, Any]:
    """Recognise a tensor name. Returns kind, layer, expert and flags; kind 'other' if unknown."""
    s = name.lower()
    out: dict[str, Any] = {"kind": "other", "layer": None, "expert": None, "aux": None, "bias": False}
    m = _LAYER_RX.search(s)
    if m:
        out["layer"] = int(m.group(1))
    m = _EXPERT_RX.search(s)
    if m:
        out["expert"] = int(m.group(1))
    base = s
    for suffix in _AUX:
        if base.endswith("." + suffix):
            out["aux"] = suffix
            base = base[: -len(suffix) - 1]
            break
    base = re.sub(r"\.(weight|bias)$", lambda mm: (out.__setitem__("bias", mm.group(1) == "bias") or ""), base)
    for p in _PACKED:
        if base.endswith("." + p):
            base = base[: -len(p) - 1]
    out["base"] = base
    last = base.rsplit(".", 1)[-1]

    def has(*toks: str) -> bool:
        return any(t in base for t in toks)

    if has("e_score_correction_bias"):
        k = "router_bias"
    elif has("shared_expert_gate", "ffn_gate_inp_shexp"):
        k = "shared_gate"
    elif has("ffn_gate_inp") or re.search(r"(mlp|moe|block_sparse_moe|feed_forward)\.(gate|router)$", base) \
            or last in ("router",):
        k = "router"
    elif has("shared_expert", "shexp"):
        k = "shared:" + (_part_of(base) or "?")
    elif has("experts", "_exps"):
        k = "expert:" + (_part_of(base) or "?")
    elif has("q_norm", "k_norm", "q_layernorm", "k_layernorm"):
        k = "qk_norm"
    elif "norm" in base or last == "ln_f":
        for key, toks in (("norm_in", ("input_layernorm", "attn_norm", "attention_norm", "ln_1")),
                          ("norm_pre_mlp", ("pre_feedforward_layernorm", "ffn_norm")),
                          ("norm_post_ffn", ("post_feedforward_layernorm",)),
                          ("norm_post_attn", ("post_attention_layernorm",)),
                          ("norm_final", ("output_norm", "model.norm", "final_layernorm", "model.final_norm"))):
            if has(*toks):
                k = key
                break
        else:
            k = "norm_final" if last == "norm" and out["layer"] is None else "norm_other"
    elif has("embed_tokens", "token_embd", "tok_embeddings", "wte", "word_embeddings"):
        k = "embed"
    elif has("lm_head") or base in ("output", "embed_out"):
        k = "lm_head"
    elif re.search(r"(self_attn|attention|attn)\.(q|k|v|o|g)_proj$", base) or re.search(r"attn_(q|k|v|output)$", base) \
            or re.search(r"attention\.w(q|k|v|o)$", base):
        t = re.search(r"(?:\.|_)(?:w)?(q|k|v|o|g|output)(?:_proj)?$", base).group(1)
        k = "attn:" + ("o" if t == "output" else t)
    elif has("qkv_proj", "attn_qkv", "query_key_value"):
        k = "attn:qkv"
    elif has("q_a_proj", "q_b_proj", "kv_a_proj", "kv_b_proj", "attn_q_a", "attn_q_b", "attn_kv_a", "attn_kv_b",
             "attn_k_b", "attn_v_b"):
        k = "attn:latent"
    elif _part_of(base) and has("mlp", "ffn", "feed_forward"):
        k = "mlp:" + (_part_of(base) or "?")
    else:
        k = "other"
    out["kind"] = k
    if out["aux"]:
        out["kind"] = "aux:" + k
    return out


# ---------------------------------------------------------------- small helpers

def _cfg(config: dict | None, key: str) -> int | None:
    v = (config or {}).get(key)
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else None


def _num(r: float) -> str:
    if r >= 10:
        return f"{r:.0f}"
    if r >= 1:
        return f"{r:.1f}"
    return f"{r:.2g}"


def _clip(s: str, n: int = 110) -> str:
    return s if len(s) <= n else s[: n - 1].rstrip(" ,;:") + "…"


def _list(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _shape_ints(shape: Any) -> list[int]:
    try:
        return [int(x) for x in shape]
    except (TypeError, ValueError):
        return []


def _head_dim(config: dict | None, rows: int, n_heads: int | None) -> int | None:
    hd = _cfg(config, "head_dim")
    if not hd:
        hs, nh = _cfg(config, "hidden_size"), _cfg(config, "num_heads")
        if hs and nh and hs % nh == 0 and rows % (hs // nh) == 0:
            hd = hs // nh
        elif n_heads and rows % n_heads == 0:
            hd = rows // n_heads
        else:
            hd = 128 if rows % 128 == 0 else 64 if rows % 64 == 0 else None
    return hd if hd and 0 < hd <= rows and rows % hd == 0 else None


def _groups(config: dict | None, extent: int, n_expected: int | None) -> dict | None:
    hd = _head_dim(config, extent, n_expected)
    return {"size": hd, "label": "head", "count": extent // hd} if hd else None


def _title_name(kind: str) -> str:
    return {"q": "Query projection", "k": "Key projection", "v": "Value projection",
            "o": "Output projection", "g": "Attention gate", "qkv": "Fused query/key/value projection",
            "latent": "Latent attention projection"}.get(kind, "Attention projection")


_MLP_NAMES = {"gate": "gate projection", "up": "up projection", "down": "down projection",
              "gate_up": "fused gate+up projection", "?": "projection"}

_READ_MATRIX = ("Each cell summarises a block of rows and columns of the matrix. "
                "A vertical line is one column across all rows; a horizontal band is a run of rows.")


def _gated_line(part: str) -> str:
    return {"gate": "gate_proj decides how much of each intermediate feature to let through (after an activation function).",
            "up": "up_proj computes the values that the gate lets through.",
            "down": "down_proj maps the gated intermediate features back to the hidden size.",
            "gate_up": "Gate and up projections stored as one matrix: first half gates, second half values."
            }.get(part, "")


def _mlp_texts(part: str, rows: int, cols: int | None, hs: int | None, who: str) -> tuple[str, str, str]:
    """what, rows, cols for a gate/up/down matrix of a (possibly expert) MLP."""
    down = part == "down"
    inter = cols if down else rows
    hid = rows if down else cols
    hid_s = f"{hid}" if hid else "all"
    if down:
        r = f"One hidden channel ({hid_s} in all): the output the {who} writes."
        c = f"One intermediate feature ({inter} in all): one gated unit of the {who}."
    else:
        r = f"One intermediate feature ({inter} in all): one unit of the {who}."
        c = (f"One hidden channel ({hid_s} in all): the same index means the same thing in every layer's input."
             if hid else "One hidden channel of the input.")
    what = f"Part of the gated feed-forward block (SwiGLU-style). {_gated_line(part)}".strip()
    return what, r, c


# ---------------------------------------------------------------- describe_tensor

def describe_tensor(name: str, shape: list[int], dtype: str, config: dict | None) -> dict:
    """What this tensor is and how to read its picture.

    Returns {
      "title": str,        # "Query projection (attention), layer 40"
      "component": str,    # attention | mlp | experts | router | shared_expert | norm |
                           # embedding | output | quant_aux | other
      "layer": int | None, "expert": int | None,
      "what": str,         # 1-3 sentences: what the tensor does in the network
      "rows": str,         # what one row is ("one query feature: 48 heads x 128")
      "cols": str,         # what one column is ("one hidden channel of the input")
      "row_groups": {"size": int, "label": str, "count": int} | None,  # e.g. heads
      "col_groups": {"size": int, "label": str, "count": int} | None,
      "reading": str,      # how to read the heatmap for this tensor, 1-2 sentences
    }
    """
    try:
        d = _describe(str(name), _shape_ints(shape), str(dtype or ""), config)
    except Exception:  # explanations must never break the viewer
        d = _fallback(str(name), _shape_ints(shape))
    d["ndim"] = len(_shape_ints(shape))
    return d


def _fallback(name: str, shape: list[int]) -> dict:
    return {"title": name or "Unnamed tensor", "component": "other", "layer": None, "expert": None,
            "what": "This tensor's role is not recognised from its name.", "rows": "One row.",
            "cols": "One column.", "row_groups": None, "col_groups": None, "reading": _READ_MATRIX}


def _describe(name: str, shape: list[int], dtype: str, config: dict | None) -> dict:
    p = _parse(name)
    kind, layer, expert = p["kind"], p["layer"], p["expert"]
    cfg = lambda k: _cfg(config, k)  # noqa: E731
    hs, nh, nkv, hd = cfg("hidden_size"), cfg("num_heads"), cfg("num_kv_heads"), cfg("head_dim")
    ne, topk = cfg("num_experts"), cfg("experts_per_tok")
    mtype = str((config or {}).get("model_type") or "").lower()
    lay = f", layer {layer}" if layer is not None else ""
    d = _fallback(name, shape)
    d["layer"], d["expert"] = layer, expert
    is1d = len(shape) == 1
    rows = shape[0] if shape else 0
    cols = 1
    for x in shape[1:]:
        cols *= x
    if is1d or not shape:
        cols = None

    # stacked experts (GGUF ffn_*_exps, HF fused experts): shape [E, out, in]
    stacked = kind.startswith("expert:") and len(shape) == 3
    if stacked:
        ax = shape.index(ne) if ne and ne in shape else 0
        rest = [x for i, x in enumerate(shape) if i != ax]
        rows, cols = rest[0], rest[1]
        n_stack = shape[ax]

    if kind.startswith("aux:"):
        inner = _describe(re.sub(r"\.(weight_scale_2|weight_scale|weight_global_scale|input_scale|input_global_scale|"
                                 r"weight_scale_inv|scale_inv|scales|qzeros|g_idx|zeros|weight_shape)$", ".weight", name),
                          [], dtype, config)
        d.update(title=f"Quantization scales for: {inner['title']}", component="quant_aux",
                 layer=inner["layer"], expert=inner["expert"])
        aux = p["aux"]
        if aux in ("weight_scale_2", "weight_global_scale", "input_global_scale"):
            what = ("A global scale for the whole tensor. The stored values times the block scales times this "
                    "number give the real weights.")
        elif aux in ("input_scale",):
            what = "A scale for the inputs of this matrix, used by the runtime. It is not a weight."
        elif aux in ("qzeros", "zeros", "g_idx"):
            what = "Bookkeeping for quantized weights (zero points or group index). Not a weight."
        else:
            what = ("Per-block scale factors. The format multiplies each block of stored values by its scale "
                    "to recover the weights (NVFP4: one FP8 scale per 16 weights; MXFP8: one power of two per 32).")
        d["what"] = f"{what} The picture shows scales, not model weights."
        d["rows"], d["cols"] = "One row of scales.", "One scale per block of weights along the input."
        d["reading"] = ("A vertical line here means one block of input columns is scaled up; "
                        "it mostly follows the size of the weights it belongs to.")
        return d

    if kind.startswith("attn:") and kind != "attn:latent" and kind != "attn:qkv":
        t = kind[5:]
        d["component"] = "attention"
        d["title"] = f"{_title_name(t)} (attention){lay}"
        if t in ("q", "k", "v", "g"):
            n_exp = nh if t in ("q", "g") else (nkv or nh)
            noun = {"q": "query", "k": "key", "v": "value", "g": "gate"}[t]
            g = _groups(config, rows, n_exp) if not is1d else None
            d["row_groups"] = g
            count = g["count"] if g else None
            size = g["size"] if g else hd
            if g:
                own = f"head h owns rows {size}h to {size}h+{size - 1}"
                if t == "k" or t == "v":
                    heads_txt = f"{count} KV heads x {size} features"
                else:
                    heads_txt = f"{count} heads x {size} features"
                d["rows"] = f"One {noun} feature: {heads_txt}; {own}."
            else:
                d["rows"] = f"One {noun} feature ({rows} in all)."
            if cols:
                d["cols"] = (f"One hidden channel ({cols} of them): the same channel index means the same thing "
                             f"in every layer's input.")
            if t == "q":
                d["what"] = ("Turns each token's hidden vector into queries: what each head looks for in other tokens."
                             + (f" This layer has {count} query heads." if count else ""))
            elif t == "k":
                share = f" Each KV head is shared by {nh // nkv} query heads." if nh and nkv and nkv < nh and nh % nkv == 0 else ""
                d["what"] = ("Turns each token's hidden vector into keys: what each token offers for queries to match."
                             + (f" This layer has {count} KV heads." if count else "") + share)
            elif t == "v":
                d["what"] = ("Turns each token's hidden vector into values: the content a head passes on when "
                             "other tokens attend to it." + (f" This layer has {count} KV heads." if count else ""))
            else:
                d["what"] = "A gate on the attention output, present in some architectures. Not every model has one."
            d["reading"] = ("Each cell summarises a block of rows and columns. A vertical line is one hidden channel "
                            "across all heads; a horizontal band is one head" + (f" ({size} rows)." if size else "."))
        else:  # o
            g = _groups(config, cols, nh) if cols else None
            d["col_groups"] = g
            d["what"] = ("Mixes the outputs of all heads and " + _WRITES + ".")
            d["rows"] = f"One hidden channel ({rows} in all): the output this matrix {_WRITES} for."
            d["cols"] = (f"One attention feature: {g['count']} heads x {g['size']} features; head h owns columns "
                         f"{g['size']}h to {g['size']}h+{g['size'] - 1}." if g else "One attention output feature.")
            d["reading"] = ("Each cell summarises a block of rows and columns. A horizontal line is one hidden "
                            "channel written to; a vertical band is one head" + (f" ({g['size']} columns)." if g else "."))
        return d

    if kind == "attn:qkv":
        d.update(component="attention", title=f"Fused query/key/value projection (attention){lay}",
                 what="Query, key and value projections stored as one matrix: the rows are the three stacked in turn.",
                 rows="One query, key or value feature.", cols=f"One hidden channel ({cols} of them)." if cols else "One hidden channel.",
                 reading=_READ_MATRIX)
        return d
    if kind == "attn:latent":
        d.update(component="attention", title=f"Latent attention projection (attention){lay}",
                 what="Part of multi-head latent attention, which squeezes queries or keys and values through a small "
                      "shared vector before expanding them to heads.",
                 rows="One output feature of this step.", cols="One input feature of this step.", reading=_READ_MATRIX)
        return d

    if kind in ("router", "router_bias", "shared_gate"):
        d["component"] = "router" if kind != "shared_gate" else "shared_expert"
        if kind == "router":
            nrows = rows or ne
            d["title"] = f"MoE router (expert selector){lay}"
            sel = f" The top {topk} scores pick the experts that run." if topk else " The top scores pick the experts that run."
            d["what"] = ("A small matrix that scores every expert for each token: the hidden vector times this matrix "
                         "gives one score per expert." + sel)
            d["rows"] = f"One expert ({nrows} in all): row e scores how well each token fits expert e."
            d["cols"] = (f"One hidden channel ({cols} of them): how much that channel pushes tokens toward each expert."
                         if cols else "One hidden channel.")
            d["reading"] = ("One row per expert. A horizontal line is one expert's whole scoring vector; "
                            "a vertical line is one hidden channel's pull on all experts.")
        elif kind == "router_bias":
            d["title"] = f"Router score bias{lay}"
            d["what"] = ("In DeepSeek-style routers, a per-expert number added to the router's scores when choosing "
                         "experts, to keep load balanced.")
            d["rows"], d["cols"] = f"One expert ({rows} in all): its bias.", "Not applicable: one value per expert."
            d["reading"] = "A single line of values, one per expert. A tall bar is an expert nudged up or down."
        else:
            d["title"] = f"Shared-expert gate{lay}"
            d["what"] = "Scales how much of the shared expert's output is added for each token."
            d["rows"], d["cols"] = "One output of the gate.", f"One hidden channel ({cols} of them)." if cols else "One hidden channel."
            d["reading"] = _READ_MATRIX
        return d

    if kind.startswith("expert:") or kind.startswith("shared:"):
        is_exp = kind.startswith("expert:")
        part = kind.split(":", 1)[1]
        d["component"] = "experts" if is_exp else "shared_expert"
        pn = _MLP_NAMES.get(part, "projection")
        if is_exp:
            who = "expert"
            if stacked:
                d["title"] = f"All experts' {pn} stacked (MoE experts){lay}"
                first = f"{n_stack} experts stored in one tensor."
            else:
                d["title"] = f"Expert {expert} {pn} (MoE experts){lay}" if expert is not None else f"Expert {pn} (MoE experts){lay}"
                first = ""
            run = (f"Only {topk} of {ne} experts run for each token." if topk and ne
                   else "Only a few experts run for each token.")
            what, r, c = _mlp_texts(part if part in ("gate", "up", "down") else "gate", rows, cols, hs, who)
            if part not in ("gate", "up", "down"):
                what = "Part of the gated feed-forward block of an expert."
            d["what"] = " ".join(x for x in (first, run, what) if x)
            if stacked:
                d["rows"], d["cols"] = r, c
                d["reading"] = ("This is a stack of experts; the picture shows them one after another, so a repeating "
                                "pattern every expert-sized block is expected.")
            else:
                d["rows"], d["cols"] = r, c
        else:
            who = "shared expert"
            d["title"] = f"Shared expert {pn} (shared expert){lay}"
            what, r, c = _mlp_texts(part if part in ("gate", "up", "down") else "gate", rows, cols, hs, who)
            d["what"] = "Runs for every token, next to the routed experts. " + what
            d["rows"], d["cols"] = r, c
        if not d["reading"] or d["reading"] == _READ_MATRIX:
            d["reading"] = ("Each cell summarises a block of rows and columns. "
                            + ("A vertical line is one hidden channel; a horizontal line is one intermediate unit."
                               if part != "down" else
                               "A horizontal line is one hidden channel written to; a vertical line is one intermediate unit."))
        return d

    if kind.startswith("mlp:"):
        part = kind[4:]
        d["component"] = "mlp"
        d["title"] = f"{_MLP_NAMES.get(part, 'projection').capitalize()} (feed-forward){lay}"
        what, r, c = _mlp_texts(part if part in ("gate", "up", "down") else "gate", rows, cols, hs, "MLP")
        d["what"] = what
        d["rows"], d["cols"] = r, c
        d["reading"] = ("Each cell summarises a block of rows and columns. "
                        + ("A vertical line is one hidden channel read by every intermediate unit; a horizontal line is one unit."
                           if part != "down" else
                           "A horizontal line is one hidden channel written to; a vertical line is one intermediate unit."))
        return d

    if kind.startswith("norm") or kind == "qk_norm":
        d["component"] = "norm"
        n = rows or hs or 0
        what = {
            "norm_in": "Rescales each hidden channel of the residual stream before the attention block.",
            "norm_pre_mlp": "Rescales each hidden channel of the residual stream before the feed-forward block.",
            "norm_post_ffn": "Rescales the feed-forward output before it is added to the residual stream.",
            "norm_post_attn": ("Rescales the attention output before it is added to the residual stream."
                               if "gemma" in mtype else
                               "Rescales each hidden channel before the feed-forward block (in Gemma-style models: the "
                               "attention output, before it is added)."),
            "norm_final": "Rescales each hidden channel once more after the last layer, before the output head.",
            "qk_norm": "Rescales each query or key feature inside a head before attention scores are computed.",
            "norm_other": "A normalization layer's per-channel gain.",
        }[kind]
        title = {"norm_in": "Attention norm gains", "norm_pre_mlp": "Pre-feed-forward norm gains",
                 "norm_post_ffn": "Post-feed-forward norm gains", "norm_post_attn": "Post-attention norm gains",
                 "norm_final": "Final norm gains", "qk_norm": "Query/key norm gains",
                 "norm_other": "Norm gains"}[kind]
        if "k_norm" in name.lower() and kind == "qk_norm":
            title = "Key norm gains"
        elif "q_norm" in name.lower() and kind == "qk_norm":
            title = "Query norm gains"
        d["title"] = f"{title} (norm){lay}"
        what += " Mostly 1-D: one gain per channel. A big gain amplifies that channel before the next block."
        if p["bias"]:
            what = "Per-channel offset added after the norm's rescaling."
            d["title"] = d["title"].replace("gains", "bias")
        d["what"] = what
        per = "feature of a head" if kind == "qk_norm" else "hidden channel"
        d["rows"] = f"One {per} ({n} in all): its gain." if n else f"One {per}: its gain."
        d["cols"] = "Not applicable: this is a single line of per-channel gains."
        d["reading"] = ("A line of per-channel gains. A tall bar is a channel that is amplified; "
                        "the same positions standing out in many layers is the pattern to look for.")
        return d

    if kind == "embed":
        d.update(component="embedding", layer=None, title="Token embeddings (embedding)",
                 what="A lookup table: row t is the starting vector for token t. The first layer reads these vectors.",
                 rows=f"One token ({rows} in all): its embedding vector." if rows else "One token's embedding vector.",
                 cols=(f"One hidden channel ({cols} of them)." if cols else "One hidden channel."),
                 reading=("Each cell summarises a block of tokens and channels. A horizontal line is one token; "
                          "a vertical line is one hidden channel across the whole vocabulary."))
        return d
    if kind == "lm_head":
        d.update(component="output", layer=None, title="Output head (output)",
                 what="Turns the final hidden vector into one score per vocabulary token. "
                      "Some models reuse the embedding matrix here.",
                 rows=f"One token ({rows} in all): row t scores token t." if rows else "One token: its score vector.",
                 cols=(f"One hidden channel ({cols} of them)." if cols else "One hidden channel."),
                 reading=("Each cell summarises a block of tokens and channels. A horizontal line is one token; "
                          "a vertical line is one hidden channel across the whole vocabulary."))
        return d

    # unknown
    d["rows"] = f"One row ({rows} in all)." if rows else "One row."
    d["cols"] = f"One column ({cols} in all)." if cols else "One column."
    return d


# ---------------------------------------------------------------- explain_pattern

_GUIDE_RIDGES = "ridges"

_NOUN = {"query": "query head", "key": "key head", "value": "value head"}


def _part(role: dict) -> str:
    t = str(role.get("title", "")).lower()
    if t.startswith("moe router") or t.startswith("router"):
        return "router"
    if t.startswith("query"):
        return "q"
    if t.startswith("key"):
        return "k"
    if t.startswith("value"):
        return "v"
    if t.startswith("output projection"):
        return "o"
    if t.startswith("token embeddings"):
        return "embed"
    if t.startswith("output head"):
        return "lm_head"
    if "down projection" in t:
        return "down"
    if "gate projection" in t or "up projection" in t or "gate+up" in t:
        return "gate_up"
    if t.startswith("quantization scales"):
        return "aux"
    return "other"


def _axis_unit(role: dict, axis: str) -> tuple[str, str]:
    text = str(role.get("rows" if axis == "row" else "cols", "")).lower()
    for pre, sing, plur in (("one hidden channel", "hidden channel", "hidden channels"),
                            ("one expert", "expert", "experts"),
                            ("one token", "token", "tokens"),
                            ("one intermediate feature", "intermediate unit", "intermediate units"),
                            ("one attention feature", "attention feature", "attention features")):
        if text.startswith(pre):
            return sing, plur
    for w in ("query", "key", "value", "gate"):
        if text.startswith(f"one {w} feature"):
            return f"{w} feature", f"{w} features"
    return axis, axis + "s"


def _spans(pattern: dict) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for r in pattern.get("ranges") or []:
        try:
            out.append((int(r[0]), int(r[1])))
        except (TypeError, ValueError, IndexError):
            continue
    if not out:
        for i in pattern.get("indices") or []:
            try:
                out.append((int(i), int(i) + 1))
            except (TypeError, ValueError):
                continue
    return out


def _span_txt(lo: int, hi: int, unit: str) -> str:
    return f"{unit} {lo}" if hi - lo <= 1 else f"{unit}s {lo}-{hi - 1}"


def _head_cover(spans: list[tuple[int, int]], size: int, count: int) -> dict[int, int]:
    cov: dict[int, int] = {}
    for lo, hi in spans:
        lo, hi = max(lo, 0), min(hi, size * count)
        h = lo // size
        while h * size < hi and h < count:
            a, b = max(lo, h * size), min(hi, (h + 1) * size)
            cov[h] = cov.get(h, 0) + max(0, b - a)
            h += 1
    return cov


def _meaning(kind: str, axis: str, part: str, role: dict, config: dict | None, hidden: bool, grouped: bool
             ) -> tuple[str, str, str | None]:
    """(meaning, confidence, guide) for a pattern. Texts say what it may mean and what it does not."""
    high, low, dead = kind.endswith("_high"), kind.endswith("_low"), kind.endswith("_dead")
    layer = role.get("layer")
    outlier = ("A hidden channel that is large in many layers is consistent with an outlier dimension "
               "(LLM.int8(), Massive Activations, Rogue Dimensions). Those papers measured activations, not weights, "
               "and big does not mean important.")
    if axis == "col" and hidden:
        if high:
            return (outlier + " Check whether the same channel stands out in other layers and in the norm gains.", PL, "ridges")
        if dead:
            return ("This matrix ignores that hidden channel: a zero column means the channel never affects its output. "
                    "Other layers may still read it.", PL, None)
        return ("This matrix reads that hidden channel weakly. Why a channel is read weakly is not known, "
                "and other layers may still use it.", NK, None)
    if axis == "row" and hidden:
        if high:
            return ("This block writes unusually strongly into that hidden channel of the residual stream. "
                    "That is consistent with an outlier dimension (LLM.int8(), Massive Activations), "
                    "seen in activations, not proven here for weights. Large is not important.", PL, "ridges")
        if dead:
            return ("This matrix never writes to that hidden channel: a zero row adds nothing to it. "
                    "Other blocks may still write to it.", PL, None)
        return ("This matrix writes only weakly to that hidden channel. Whether that matters is not known.", NK, None)
    if part in ("q", "k") and axis == "row":
        if high:
            return ("Larger query or key weights give larger attention scores, which makes that head's attention "
                    "sharper. It does not show the head matters more: big is not important.", PL, None)
        return ("Near-zero query or key features inside a head may be rotary-position (RoPE) frequency pairs that "
                "matter little, or a head that was pruned or never used. Weights alone cannot tell which. "
                "A weak head is not a broken head.", NK, None)
    if part == "v" and axis == "row":
        if high:
            return ("This head passes on larger values. Whether it matters more is not known.", NK, None)
        if dead:
            return ("Zero value rows pass nothing through those features, so the head adds little to the output. "
                    "It may be pruned or unused.", PL, None)
        return ("Small value weights mean the head passes on small values. It may matter little, "
                "but this is not known.", NK, None)
    if part == "o" and axis == "col":
        if dead:
            return ("A zero column means that attention feature never reaches the output. "
                    "A whole dead head may be pruned or unused.", PL, None)
        if high:
            return ("This head's output is mixed in more strongly than the others. Whether it matters more is not known.",
                    NK, None)
        return ("This head's output is mixed in weakly. Whether it matters little is not known.", NK, None)
    if part == "router" and axis == "row":
        if high:
            return ("This expert's scoring vector is larger, so its scores swing more. It may be picked more often, "
                    "but the router can also use a bias, so check real routing counts.", NK, None)
        return ("This expert's scoring vector is smaller, so its scores swing less. It may be picked less often, "
                "but the router can also use a bias, so check real routing counts.", NK, None)
    if part == "embed" and axis == "row":
        if high:
            return ("This token's embedding is larger than typical. Why is not known.", NK, None)
        return ("Rows near zero often belong to tokens that are rare or never seen in training, such as reserved or "
                "padding slots. This is a common pattern, not shown for this model.", PL, None)
    if part == "down" and axis == "col" and high:
        extra = (" In several model families a single large down_proj weight in an early layer is a 'super weight' "
                 "(Super Weight); not every model has one." if isinstance(layer, int) and layer <= 5 else "")
        return ("That intermediate unit feeds the output strongly. Big is not important, so this is not a ranking." + extra,
                PL if extra else NK, "ridges" if extra else None)
    if axis == "col" and high:
        return ("That input feature is read more strongly than the rest. What it means is not known.", NK, None)
    if axis == "row" and (low or dead):
        return ("That unit's weights are small, so it may be an unused unit. This is not known.", NK, None)
    if axis == "col" and (low or dead):
        return ("That input feature is read weakly by this matrix. What it means is not known.", NK, None)
    return ("A group of rows is larger than the rest. What it means is not known.", NK, None)


def _g(x: float) -> str:
    return f"{x:.3g}"


def _idx(indices: list, limit: int = 4) -> str:
    shown = ", ".join(str(int(i)) for i in indices[:limit])
    return shown + (" \u2026" if len(indices) > limit else "")


# What a picture's features are, in general. Each row says what to look for and what it may mean, with the
# reference's confidence label (goal/reference/interpretation.md: outlier dimensions, the super weight).
SHAPE_LEGEND = [
    {"look": "A tall or dark vertical stripe: one column far from the rest",
     "means": "One input channel with unusually large weights: an outlier input channel. The reference ties such "
              "channels to activation outliers that the model leans on, and to where low-bit quantization hurts most.",
     "label": PL},
    {"look": "A horizontal stripe: one row, or a block of rows, far from the rest",
     "means": "One output feature stands out, or a group of rows does (for attention, a block of rows is one head). "
              "Rows are what the tensor writes, so this is a feature the layer emits strongly.",
     "label": PL},
    {"look": "An isolated spike or bright cell",
     "means": "A few very large weights (a heavy tail). A single such 'super weight' in an early feed-forward "
              "down projection is reported to matter a lot in several model families, not in all.",
     "label": PL},
    {"look": "A flat, grey plane",
     "means": "Weights close to zero over a region. By itself this does not say the model ignores that region.",
     "label": NK},
    {"look": "Stripes or rays in a side-on view, or a spiky histogram",
     "means": "A quantized format: the file stores a few levels times a scale. That comes from the storage "
              "format, not from what the model learned.",
     "label": WE},
    {"look": "Even speckle with no stripes",
     "means": "Weights of similar size everywhere: no outlier channel or feature in this tensor.",
     "label": ""},
]


def tensor_reading(res: dict, role: dict, name: str = "") -> dict:
    """A live reading of ONE tensor's picture: what each axis is, what this tensor's numbers say, and a generic legend.

    ``res`` is the inspect result (stats and patterns), ``role`` the describe_tensor result. Every observation
    is a measurement of this tensor; the legend carries the reference's labels. Never raises."""
    try:
        return _tensor_reading(res if isinstance(res, dict) else {}, role if isinstance(role, dict) else {}, name)
    except Exception:  # explanations must never break the viewer
        return {"axes": {}, "headline": "", "points": [], "legend": SHAPE_LEGEND, "if_changed": {}}


def _tensor_reading(res: dict, role: dict, name: str) -> dict:
    st = res.get("stats") or {}
    shape = res.get("shape") or []
    one_d = len(shape) <= 1
    rms, mx, mean, std = (st.get(k) for k in ("rms", "maxabs", "mean", "std"))
    pats = res.get("patterns") or []
    points: list[str] = []
    axes = {
        "x": "Columns (X axis): " + (str(role.get("cols") or "input features") if not one_d else "the channels, in order"),
        "y": "Rows (Y axis): " + (str(role.get("rows") or "output features") if not one_d else "none: this is a single list of values"),
        "z": "Height and colour (default): how large the weights in each block are (their RMS), on a fixed scale that is "
             "never rescaled per tensor, so a tensor with larger weights really looks taller and brighter. The "
             "'Height shows' menu switches to the signed average (orange above zero, blue below) or the peak weight.",
    }
    if isinstance(rms, (int, float)) and rms == rms and rms > 0:
        peak = f" The largest weight is {_g(mx / rms)}x that." if isinstance(mx, (int, float)) and mx == mx else ""
        points.append(f"Typical weight size (RMS) is {_g(rms)}.{peak}")
    if one_d and isinstance(st.get("min"), (int, float)) and isinstance(st.get("max"), (int, float)):
        points.append(f"One value per channel, from {_g(st['min'])} to {_g(st['max'])}.")
    elif all(isinstance(v, (int, float)) and v == v for v in (mean, std)) and std > 0:
        if abs(mean) < 0.1 * std:
            points.append("Weights are balanced around zero (the average is close to nothing), so the surface has "
                          "as much blue as orange.")
        else:
            points.append(f"Weights lean {'positive' if mean > 0 else 'negative'}: the average is {_g(mean)} against a "
                          f"spread of {_g(std)}, so the surface sits {'above' if mean > 0 else 'below'} zero.")
    zf = st.get("zero_fraction")
    if isinstance(zf, (int, float)) and zf >= 0.01:
        points.append(f"{zf * 100:.1f}% of the weights are exactly zero.")
    stripes = 0
    for p in pats:
        k, ax = p.get("kind"), p.get("axis")
        n = len(p.get("indices") or [])
        if k in ("col_high", "row_high") and n:
            stripes += 1
            unit = ("input channel (column)" if n == 1 else "input channels (columns)") if ax == "col" else (
                "output feature (row)" if n == 1 else "output features (rows)")
            r = p.get("ratio")
            points.append(f"{n} {unit} {'is' if n == 1 else 'are'} far larger than typical, seen as {'a ' if n == 1 else ''}{'vertical' if ax == 'col' else 'horizontal'} "
                          f"{'stripe' if n == 1 else 'stripes'} (for example {'column' if ax == 'col' else 'row'} {_idx(p['indices'])}"
                          + (f", about {_g(r)}x the typical size" if isinstance(r, (int, float)) and r else "") + ").")
        elif k in ("col_dead", "row_dead") and n:
            points.append(f"{n} {'columns' if ax == 'col' else 'rows'} are all (almost) zero, for example {_idx(p['indices'])}.")
        elif k == "heavy_tail":
            r = p.get("ratio")
            points.append("A few weights are far larger than the rest" + (f" (the largest is {_g(r)}x the typical size)." if r else "."))
        elif k == "discrete_levels":
            points.append(f"The weights sit on only about {p.get('count')} distinct levels: a quantized format.")
    if one_d:
        headline = "A single line of per-channel values: read it as a bar chart, one bar per channel."
    elif stripes:
        headline = "Stripes: a few channels or features are much larger than the rest of this tensor."
    elif any(p.get("kind") == "heavy_tail" for p in pats):
        headline = "Mostly even, with a few very large weights standing out as spikes."
    elif any(p.get("kind") == "discrete_levels" for p in pats):
        headline = "Quantized: the weights take only a few distinct values."
    else:
        headline = "No stripes and no spikes beyond the usual spread: an even surface."
    return {"axes": axes, "headline": headline, "points": points, "legend": SHAPE_LEGEND,
            "if_changed": {"known": FEATURES["similar"]["known"], "known_label": FEATURES["similar"]["known_label"],
                           "unknown": ("What a particular change of training data or recipe does to this tensor is not "
                                       "known from the reference. To see it, open the same tensor in another model and "
                                       "compare the pictures."),
                           "unknown_label": NK}}


def explain_pattern(pattern: dict, role: dict, config: dict | None) -> dict:
    """Explain one detected pattern (see model_viz.tensor_inspect for the pattern schema).

    Returns {"headline": str, "meaning": str, "confidence": str (a LABELS value),
             "guide": str | None (an /guide#... anchor or None)}
    """
    try:
        pattern = pattern if isinstance(pattern, dict) else {}
        out = _explain(pattern, role if isinstance(role, dict) else {}, config)
    except Exception:
        out = {"headline": f"Pattern: {pattern.get('kind', 'unknown') if isinstance(pattern, dict) else 'unknown'}",
               "meaning": "Nothing is known about this pattern.", "confidence": NK, "guide": None}
    out["headline"] = _clip(out["headline"])
    return out


def _explain(pattern: dict, role: dict, config: dict | None) -> dict:
    kind = str(pattern.get("kind") or "")
    axis = pattern.get("axis")
    if axis not in ("row", "col"):
        axis = "row" if kind.startswith("row") else "col" if kind.startswith("col") else None
    ratio = pattern.get("ratio")
    try:
        ratio = float(ratio) if ratio is not None else None
    except (TypeError, ValueError):
        ratio = None
    part = _part(role)

    if kind == "discrete_levels":
        n = pattern.get("count")
        head = (f"Weights sit on only about {n} distinct levels" if isinstance(n, int) and n > 0
                else "Weights sit on a small set of discrete levels")
        return {"headline": head,
                "meaning": ("Quantized formats (FP4, FP8, Q4 and similar) store a few levels times a per-block scale. "
                            "Side-on 3D views therefore show stripes or rays and the histogram is spiky. "
                            "This comes from the storage format, not from what the model learned."),
                "confidence": WE, "guide": None}
    if kind == "heavy_tail":
        head = (f"A few weights are about {_num(ratio)}x the typical size" if ratio and ratio > 0
                else "A few weights are far larger than the rest")
        return {"headline": head,
                "meaning": ("Rare, very large weights are known in LLMs (LLM.int8() outlier features; the Super Weight "
                            "paper), and they are where low-bit quantization does the most damage. "
                            "Large is not the same as important, and not every model has them."),
                "confidence": PL, "guide": "ridges"}
    if kind == "sparse":
        head = "Many weights are zero or near zero"
        return {"headline": head,
                "meaning": ("The matrix may have been pruned, or low-bit rounding turned small weights into zero. "
                            "Weights alone cannot tell which. Whether it matters is not known."),
                "confidence": NK, "guide": None}
    if kind == "row_block_structure":
        spans = _spans(pattern)
        g = role.get("row_groups")
        aligned = bool(g and spans and all(lo % g["size"] == 0 and (hi - lo) % g["size"] == 0 for lo, hi in spans))
        n = pattern.get("count") or len(spans)
        if g and aligned:
            head = f"Rows fall into blocks of different size, lined up with the {g['size']}-row heads"
            mean = ("The blocks follow head boundaries, so heads differ in overall weight size. "
                    "Whether that matters is not known.")
        else:
            head = f"Rows fall into {n} blocks of different size" if n else "Rows fall into blocks of different size"
            mean = "Neighbouring groups of rows differ in weight size. What this means is not known."
        return {"headline": head, "meaning": mean, "confidence": NK, "guide": None}

    if kind not in ("col_high", "row_high", "col_low", "row_low", "col_dead", "row_dead") or axis is None:
        return {"headline": f"Pattern: {kind}" if kind else "Unrecognised pattern",
                "meaning": "No explanation for this pattern is known.", "confidence": NK, "guide": None}

    high, dead = kind.endswith("_high"), kind.endswith("_dead")
    if role.get("component") == "norm" or role.get("ndim") == 1:
        return _explain_gains(kind, high, dead, ratio, pattern, role)
    sing, plur = _axis_unit(role, axis)
    hidden = sing == "hidden channel"
    spans = _spans(pattern)
    g = role.get("row_groups" if axis == "row" else "col_groups")
    typ = "the typical column" if axis == "col" else "the typical row"
    if dead:
        state = "near zero"
    elif ratio is not None:
        state = f"{_num(ratio)}x {typ}"
    else:
        state = "much higher than typical" if high else "much lower than typical"
    n_items = pattern.get("count") if isinstance(pattern.get("count"), int) else sum(hi - lo for lo, hi in spans)
    grouped = False

    if g and spans and isinstance(g.get("size"), int) and g["size"] > 0:
        size, count = g["size"], int(g.get("count") or 0)
        cov = _head_cover(spans, size, count) if count else {}
        if cov:
            grouped = True
            noun = _NOUN.get({"q": "query", "k": "key", "v": "value"}.get(part, ""), "head")
            full = [h for h, c in cov.items() if c >= 0.75 * size]
            if full and len(full) == len(cov):
                if len(full) == 1:
                    h = full[0]
                    if high:
                        head = f"Rows {h * size}-{h * size + size - 1}: {noun} {h} of {count} is {state}"
                        if axis == "col":
                            head = f"Columns {h * size}-{h * size + size - 1}: {noun} {h} of {count} is {state}"
                    else:
                        what = "mostly off" if dead or (ratio is not None and ratio < 0.2) else "much weaker"
                        unit = "Columns" if axis == "col" else "Rows"
                        head = f"{unit} {h * size}-{h * size + size - 1} are {state}: {noun} {h} of {count} is {what}"
                else:
                    hs_ = sorted(full)
                    word = "stronger" if high else "weaker"
                    shown = [str(h) for h in hs_[:6]] + (["…"] if len(hs_) > 6 else [])
                    head = f"{len(hs_)} {noun}s are much {word} than the rest ({', '.join(shown)})"
            else:
                items = sorted(cov)
                unit = "column" if axis == "col" else "row"
                if all(hi - lo == 1 for lo, hi in spans) and len(spans) <= 3:
                    lead = _list([f"{lo}" for lo, _ in spans])
                    unit_p = unit + ("s" if len(spans) > 1 else "")
                    lead_txt = f"{unit_p.capitalize()} {lead} {'is' if len(spans) == 1 else 'are'} {state}"
                    where = _list([f"head {lo // size}" for lo, _ in spans]) if len(spans) > 1 else f"head {spans[0][0] // size}"
                    head = f"{lead_txt}, in {where}" if len(spans) == 1 else f"{lead_txt}: {where}"
                else:
                    total = sum(cov.values())
                    shown = _list([f"head {h}" for h in items[:3]]) + (" and more" if len(items) > 3 else "")
                    head = f"{total} {unit}s are {state}, in {shown}"
    if not grouped:
        if not spans:
            head = f"{plur.capitalize()} are {state}" if n_items != 1 else f"A {sing} is {state}"
        elif len(spans) == 1 and spans[0][1] - spans[0][0] == 1 or (not pattern.get("ranges") and len(spans) == 1):
            lo = spans[0][0]
            head = f"{sing.capitalize()} {lo} is {state}"
        elif len(spans) <= 3 and all(hi - lo == 1 for lo, hi in spans):
            idx = _list([str(lo) for lo, _ in spans])
            head = f"{plur.capitalize()} {idx} are {state}"
        elif pattern.get("ranges") and len(spans) == 1:
            head = f"{plur.capitalize()} {spans[0][0]}-{spans[0][1] - 1} are {state}"
        else:
            idx = pattern.get("indices") or []
            lead = ", ".join(str(i) for i in idx[:3]) if idx else ""
            n = n_items or len(spans)
            head = (f"{n} {plur}, strongest {lead}, are up to {state}" if high and lead
                    else f"{n} {plur} are {state}" if not lead else f"{n} {plur} ({lead} …) are {state}")

    meaning, label, guide = _meaning(kind, axis, part, role, config, hidden, grouped)
    return {"headline": head, "meaning": meaning, "confidence": label, "guide": guide}


def _explain_gains(kind: str, high: bool, dead: bool, ratio: float | None, pattern: dict, role: dict) -> dict:
    """Patterns of a 1-D tensor (norm gains): there are no rows or columns, only channels."""
    spans = _spans(pattern)
    n = pattern.get("count") if isinstance(pattern.get("count"), int) else sum(hi - lo for lo, hi in spans)
    idx = [str(i) for i in (pattern.get("indices") or [])][:3]
    if not idx:
        idx = [str(lo) if hi - lo == 1 else f"{lo}-{hi - 1}" for lo, hi in spans[:3]]
    who = ("Channel " if n == 1 else "Channels ") + _list(idx) if idx else (f"{n} channels" if n != 1 else "One channel")
    if n > len(idx) > 0:
        who += f" and {n - len(idx)} more"
    if dead:
        state = "a gain of about zero"
    elif ratio is not None:
        state = f"{_num(ratio)}x the typical gain"
    else:
        state = "a much higher gain than typical" if high else "a much lower gain than typical"
    head = f"{who} {'has' if n == 1 else 'have'} {state}"
    if high:
        meaning = ("These hidden channels are amplified before the next block. A channel that stands out in the gains "
                   "of many layers is consistent with an outlier dimension (LLM.int8(), Massive Activations, Rogue "
                   "Dimensions). Those papers measured activations, not gains, and big does not mean important.")
        return {"headline": head, "meaning": meaning, "confidence": PL, "guide": "ridges"}
    if dead:
        return {"headline": head, "meaning": ("These channels are switched off by this norm: whatever they carry is "
                                              "multiplied by about zero before the next block."),
                "confidence": PL, "guide": None}
    return {"headline": head, "meaning": ("These channels are damped before the next block. Why a gain is small is "
                                          "not known, and other layers may still carry the channel."),
            "confidence": NK, "guide": None}


# ---------------------------------------------------------------- explain_format

def explain_format(dtype: str, quant: dict | None) -> dict:
    """What the storage format means for the picture (BF16, FP8, NVFP4, MXFP8, GGUF Q4_K...).

    Returns {"headline": str, "meaning": str, "confidence": str}
    """
    try:
        hay = " ".join([str(dtype or "")] + [str(v) for v in (quant or {}).values() if isinstance(v, (str, int))]).upper()
    except Exception:
        hay = str(dtype or "").upper()
    hay = hay.replace("-", "").replace(" ", "")

    def has(*t: str) -> bool:
        return any(x in hay for x in t)

    def out(h: str, m: str, c: str = WE) -> dict:
        return {"headline": h, "meaning": m, "confidence": c}

    if has("NVFP4"):
        return out("NVFP4: 4-bit values, one scale per 16 weights",
                   "Each weight is one of 16 values (0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives) times an FP8 scale "
                   "shared by 16 weights, plus a global scale. Expect stripes at a few levels and faint block patterns "
                   "every 16 columns. They come from the format, not the model.")
    if has("MXFP4"):
        return out("MXFP4: 4-bit values, one power-of-two scale per 32 weights",
                   "Each weight is a 4-bit value (E2M1) times a power of two shared by 32 weights. "
                   "Expect a few levels and faint block patterns every 32 columns. They come from the format.")
    if has("MXFP8"):
        return out("MXFP8: 8-bit values, one power-of-two scale per 32 weights",
                   "Each weight is an FP8 value times a power of two shared by 32 weights. "
                   "Faint block patterns every 32 columns are expected and come from the format.")
    if has("F8E4M3", "FP8", "E4M3", "F8E5M2", "E5M2", "FLOAT8"):
        return out("FP8: 8-bit floating point",
                   "Each weight has about 256 possible values, so the picture is nearly as smooth as BF16 but rounded. "
                   "If the file stores block scales, faint block patterns can follow them.")
    if has("BF16", "BFLOAT16"):
        return out("BF16: 16-bit floating point",
                   "Full training-style precision (about 3 significant digits). No grid of levels: "
                   "what you see is the weights, not the storage format.")
    if has("F16", "FP16", "FLOAT16", "HALF"):
        return out("F16: 16-bit floating point",
                   "About 3 to 4 significant digits. No visible grid of levels: what you see is the weights.")
    if has("F32", "FP32", "FLOAT32"):
        return out("F32: 32-bit floating point", "Full precision. No visible grid of levels: what you see is the weights.")
    if has("F64", "FP64", "FLOAT64"):
        return out("F64: 64-bit floating point", "Full precision. No visible grid of levels.")
    if has("Q8_0"):
        return out("Q8_0: 8-bit, one scale per 32 weights",
                   "Each weight is an 8-bit integer times a scale shared by 32 weights. "
                   "Nearly lossless; the picture looks like the original with faint 32-column block steps.")
    if has("Q4_0", "Q4_1"):
        return out("Q4: 4-bit, one scale per 32 weights",
                   "Each weight is one of 16 levels times a scale shared by 32 weights. "
                   "Expect stripes and a spiky histogram, and faint block patterns every 32 columns.")
    if has("Q5_0", "Q5_1"):
        return out("Q5: 5-bit, one scale per 32 weights",
                   "Each weight is one of 32 levels times a scale shared by 32 weights. "
                   "Expect faint block patterns every 32 columns.")
    if has("Q2_K", "Q3_K"):
        return out("Q2_K / Q3_K: 2 to 3 bits, nested block scales",
                   "Each weight has only 4 or 8 levels, scaled per 16 weights inside a 256-weight block. "
                   "Expect coarse stripes and block patterns every 16 and 256 columns. They come from the format.")
    if has("Q4_K"):
        return out("Q4_K: 4-bit, nested block scales",
                   "Each weight is one of 16 levels, scaled per 32 weights inside a 256-weight block. "
                   "Expect stripes in side-on views and faint block patterns every 32 columns. They come from the format.")
    if has("Q5_K"):
        return out("Q5_K: 5-bit, nested block scales",
                   "Each weight is one of 32 levels, scaled per 32 weights inside a 256-weight block. "
                   "Expect faint block patterns every 32 columns.")
    if has("Q6_K"):
        return out("Q6_K: 6-bit, nested block scales",
                   "Each weight is one of 64 levels, scaled per 16 weights inside a 256-weight block. "
                   "Close to the original; block patterns are faint.")
    if has("IQ1", "IQ2", "IQ3", "IQ4"):
        return out("IQ: 1 to 4 bits via a lookup table",
                   "Weights are picked from a small codebook of patterns, then scaled per block. "
                   "Expect very coarse levels; block patterns come from the format, not the model.")
    if has("I8", "U8", "INT8", "I4", "INT4", "I32", "I16"):
        return out(f"{str(dtype).upper()}: integer storage",
                   "Integers, often quantized weights or packed data. If the weights are packed or scaled elsewhere, "
                   "the picture shows stored integers, not the real weights.", PL)
    return out(str(dtype or "unknown format"), "This storage format is not known to the explainer, so no reading "
               "of its levels or block patterns is offered.", NK)


# ---------------------------------------------------------------- describe_model

def describe_model(config: dict | None, fmt: str, tensor_count: int) -> dict:
    """Model summary for the page header.

    Returns {"title": str, "facts": [[label, value_str], ...], "what": str}
    """
    cfg = lambda k: _cfg(config, k)  # noqa: E731
    layers, hs, nh, nkv, hd = cfg("num_layers"), cfg("hidden_size"), cfg("num_heads"), cfg("num_kv_heads"), cfg("head_dim")
    ne, topk, inter, minter, vocab = (cfg("num_experts"), cfg("experts_per_tok"), cfg("intermediate_size"),
                                      cfg("moe_intermediate_size"), cfg("vocab_size"))
    moe = bool(ne and ne > 1)
    mt = str((config or {}).get("model_type") or "").replace("_", " ").replace("-", " ").strip()
    parts = []
    if mt:
        parts.append(mt.title() + (" (MoE)" if moe else ""))
    elif moe:
        parts.append("MoE model")
    else:
        parts.append("Model")
    if layers:
        parts.append(f"{layers} layers")
    if hs:
        parts.append(f"hidden {hs}")
    facts: list[list[str]] = []
    if layers:
        facts.append(["Layers", str(layers)])
    if hs:
        facts.append(["Hidden size", str(hs)])
    if nh:
        a = f"{nh} query heads"
        if nkv:
            a += f", {nkv} KV heads"
        if hd:
            a += f", {hd} per head"
        facts.append(["Attention", a])
    if moe:
        facts.append(["Experts", f"{ne} per layer" + (f", {topk} active per token" if topk else "")])
        if minter:
            facts.append(["Expert size", f"{minter} intermediate features"])
    if inter:
        facts.append(["Feed-forward size" if not moe else "Dense feed-forward size", str(inter)])
    if vocab:
        facts.append(["Vocabulary", f"{vocab:,} tokens"])
    if fmt:
        facts.append(["Format", str(fmt)])
    if isinstance(tensor_count, int) and tensor_count >= 0:
        facts.append(["Tensors", f"{tensor_count:,}"])
    sents = []
    if layers and hs:
        sents.append(f"A decoder-only transformer: {layers} layers, each reading and updating a {hs}-channel hidden vector "
                     "per token.")
    elif layers or hs:
        sents.append("A decoder-only transformer built from repeated layers over a shared hidden vector.")
    if nh and nkv and nkv < nh:
        sents.append(f"Attention shares each key/value head between {nh // nkv if nh % nkv == 0 else nh / nkv:g} "
                     "query heads (grouped-query attention).")
    if moe:
        sents.append("Each layer's feed-forward block is split into experts"
                     + (f"; a router picks {topk} of {ne} for each token." if topk else "; a router picks a few for each token."))
    elif inter:
        sents.append("Each layer has one dense feed-forward block.")
    return {"title": " · ".join(parts), "facts": facts, "what": " ".join(sents)}


# ---------------------------------------------------------------- glossary

_GLOSSARY = {
    "RMS": "Root mean square: the typical size of a set of numbers, ignoring sign. The picture's brightness is based on it.",
    "hidden channel": "One of the numbers in the vector the model keeps for each token. The same index means the same channel in every layer.",
    "hidden size": "How many channels the per-token vector has. Most weight matrices have this as one side.",
    "row": "In a weight matrix, one output feature. Row r holds the weights that compute output number r.",
    "column": "In a weight matrix, one input feature. Column c holds how strongly every output reads input c.",
    "head": "One attention unit with its own queries and keys. It looks at other tokens and passes on what it finds.",
    "KV head (GQA)": "A key/value head shared by several query heads (grouped-query attention). It saves memory.",
    "query/key/value": "Query: what a token looks for. Key: what a token offers. Value: what it passes on when matched.",
    "projection": "A matrix multiplication that maps one vector to another, such as hidden size to attention features.",
    "MLP / feed-forward": "The block after attention. It expands each token's vector, applies an activation, and shrinks it back.",
    "gated MLP (SwiGLU)": "A feed-forward block where a gate branch (through an activation) multiplies an up branch, then down maps back.",
    "expert": "One feed-forward block among many in a mixture-of-experts layer. Only a few run for each token.",
    "router": "A small matrix that scores every expert for a token. The top scores choose which experts run.",
    "shared expert": "An expert that runs for every token, alongside the routed experts.",
    "norm gain": "A per-channel multiplier in a normalization layer. A big gain amplifies that channel.",
    "quantization": "Storing weights with fewer bits, as a few levels times a scale. It saves memory at some loss of detail.",
    "block scale": "One scale factor shared by a small block of weights (16 or 32). It restores the real size.",
    "outlier channel": "A hidden channel with unusually large values, in the same place across layers. It affects quantization.",
    "kurtosis": "How heavy a distribution's tails are. High kurtosis means a few values far from the rest.",
    "symlog": "A colour scale that is linear near zero and logarithmic far out, so both small and large weights show.",
    "layer": "One repeat of the transformer block (attention plus feed-forward). The model stacks dozens of them.",
    "residual stream": "The running per-token vector that every block reads from and adds its output to.",
    "RoPE": "Rotary position embedding: it rotates pairs of query and key features by position-dependent angles.",
}


def glossary() -> dict[str, str]:
    """Short definitions for hover help: {"RMS": "...", "hidden channel": "...", ...}."""
    return dict(_GLOSSARY)
