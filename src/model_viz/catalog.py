"""Compact tensor catalog (navigation tree) and normalized model config."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

from model_viz.fingerprint import layer_of
from model_viz.readers import gguf_metadata

MAX_CONFIG_BYTES = 2 * 1024 * 1024
FAMILY_MIN = 8

GROUP_ORDER = ("embedding", "output", "attention", "norm", "router", "shared_expert", "experts",
               "mlp", "other")
_GROUP_RANK = {g: i for i, g in enumerate(GROUP_ORDER)}

_AUX_SUFFIXES = ("input_global_scale", "weight_global_scale", "input_scale", "weight_scale_2",
                 "output_scale", "k_scale", "v_scale", "weight_scale", "global_scale")

_ATTN_TOKENS = ("q_proj", "k_proj", "v_proj", "o_proj", "g_proj", "qkv", "attn_q", "attn_k",
                "attn_v", "attn_output", "self_attn", ".attn.", "attention")


# ---------------------------------------------------------------- config

def _int(v: Any) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int) and v >= 0:
        return v
    if isinstance(v, float) and v.is_integer() and v >= 0:
        return int(v)
    return None


def _first(cfgs: list[dict], *keys: str) -> Any:
    for c in cfgs:
        for k in keys:
            if c.get(k) is not None:
                return c[k]
    return None


def _read_config_json(path: Path) -> dict | None:
    cfg = path.parent / "config.json"
    try:
        with cfg.open("rb") as f:
            data = f.read(MAX_CONFIG_BYTES + 1)
        if len(data) > MAX_CONFIG_BYTES:
            return None
        doc = json.loads(data.decode("utf-8"))
    except (OSError, ValueError, RecursionError, MemoryError):
        return None
    return doc if isinstance(doc, dict) else None


def _normalize_hf(doc: dict) -> dict:
    cfgs = [doc]
    for k in ("text_config", "llm_config", "language_config"):
        if isinstance(doc.get(k), dict):
            cfgs.append(doc[k])
    arch = doc.get("architectures")
    qc = _first(cfgs, "quantization_config")
    method = fmt = None
    if isinstance(qc, dict):
        method, fmt = qc.get("quant_method"), qc.get("format")
        method = method if isinstance(method, str) else None
        fmt = fmt if isinstance(fmt, str) else None
    heads = _int(_first(cfgs, "num_attention_heads", "n_head", "num_heads", "n_heads"))
    hidden = _int(_first(cfgs, "hidden_size", "n_embd", "d_model", "dim"))
    head_dim = _int(_first(cfgs, "head_dim"))
    if head_dim is None and hidden and heads:
        head_dim = hidden // heads
    mt = _first(cfgs, "model_type")
    return {
        "model_type": mt if isinstance(mt, str) else None,
        "architectures": [a for a in arch if isinstance(a, str)] if isinstance(arch, list) else None,
        "hidden_size": hidden,
        "num_layers": _int(_first(cfgs, "num_hidden_layers", "n_layer", "num_layers", "n_layers")),
        "num_heads": heads,
        "num_kv_heads": _int(_first(cfgs, "num_key_value_heads", "n_head_kv", "num_kv_heads")),
        "head_dim": head_dim,
        "intermediate_size": _int(_first(cfgs, "intermediate_size", "ffn_dim", "n_inner")),
        "moe_intermediate_size": _int(_first(cfgs, "moe_intermediate_size")),
        "num_experts": _int(_first(cfgs, "num_experts", "n_routed_experts", "num_local_experts")),
        "experts_per_tok": _int(_first(cfgs, "num_experts_per_tok", "experts_per_token", "top_k")),
        "vocab_size": _int(_first(cfgs, "vocab_size")),
        "quant_method": method or fmt,
        "quant_format": fmt,
    }


def _normalize_gguf(md: dict) -> dict:
    arch = md.get("general.architecture")
    arch = arch if isinstance(arch, str) else None

    def g(suffix: str) -> Any:
        return md.get(f"{arch}.{suffix}") if arch else None

    hidden = _int(g("embedding_length"))
    heads = _int(g("attention.head_count"))
    head_dim = _int(g("attention.key_length"))
    if head_dim is None and hidden and heads:
        head_dim = hidden // heads
    return {
        "model_type": arch,
        "architectures": [arch] if arch else None,
        "hidden_size": hidden,
        "num_layers": _int(g("block_count")),
        "num_heads": heads,
        "num_kv_heads": _int(g("attention.head_count_kv")),
        "head_dim": head_dim,
        "intermediate_size": _int(g("feed_forward_length")),
        "moe_intermediate_size": _int(g("expert_feed_forward_length")),
        "num_experts": _int(g("expert_count")),
        "experts_per_tok": _int(g("expert_used_count")),
        "vocab_size": _int(g("vocab_size")),
        "quant_method": "gguf",
        "quant_format": None,
    }


def model_config(path: Path) -> dict | None:
    """Normalized config (keys with unknown values are None), or None when unavailable."""
    path = Path(path)
    try:
        if path.suffix == ".gguf":
            norm = _normalize_gguf(gguf_metadata(path))
        else:
            doc = _read_config_json(path)
            if doc is None:
                return None
            norm = _normalize_hf(doc)
    except (OSError, ValueError, struct.error):
        return None
    return norm


# ---------------------------------------------------------------- catalog

def _component(name: str) -> str:
    n = name
    if "embed_tokens" in n or "token_embd" in n or n.endswith("wte.weight") or ".wte." in n:
        return "embedding"
    if "lm_head" in n or n == "output.weight" or n.startswith("output."):
        return "output"
    if "norm" in n:
        return "norm"
    if "ffn_gate_inp" in n or "router" in n or (n.endswith(".gate.weight") and "proj" not in n):
        return "router"
    if "shared_expert" in n or "ffn_gate_shexp" in n or "ffn_up_shexp" in n or "ffn_down_shexp" in n:
        return "shared_expert"
    if ".experts." in n or "_exps" in n:
        return "experts"
    for t in _ATTN_TOKENS:
        if t in n:
            return "attention"
    if "gate_proj" in n or "up_proj" in n or "down_proj" in n or "ffn_" in n or ".mlp." in n:
        return "mlp"
    return "other"


def _is_aux(name: str, shape: tuple) -> bool:
    if len(shape) > 1 or math.prod(shape) != 1:
        return False
    return name.endswith(_AUX_SUFFIXES)


def _label(name: str, layer: int | None) -> str:
    s = name
    if layer is not None:
        for marker in (f"layers.{layer}.", f"blk.{layer}."):
            i = s.find(marker)
            if i >= 0:
                s = s[i + len(marker):]
                break
    if s.endswith(".weight"):
        s = s[: -len(".weight")]
    if s.startswith("mlp.experts."):
        s = s[4:]
    return s


def _runs(idx: list[int]) -> bool:
    return idx == list(range(idx[0], idx[0] + len(idx)))


def _split_key(name: str, layer: int | None) -> tuple[str, int] | None:
    """(template with {E}, index) for the last integer path segment that is not the layer."""
    parts = name.split(".")
    skip = -1
    if layer is not None:
        ls = str(layer)
        for i in range(1, len(parts)):
            if parts[i] == ls and parts[i - 1] in ("layers", "blk"):
                skip = i
                break
    for i in range(len(parts) - 1, -1, -1):
        p = parts[i]
        if i != skip and p.isdigit() and len(p) < 8:
            parts[i] = "{E}"
            return ".".join(parts), int(p)
    return None


def _layer_entry(layer: int | None, rows: list[tuple[str, str, tuple]]) -> dict:
    singles: list[tuple[str, str, tuple]] = []
    fams: dict[str, list[tuple[int, str, str, tuple]]] = {}
    hidden = 0
    for name, dtype, shape in rows:
        if _is_aux(name, shape):
            hidden += 1
            continue
        k = _split_key(name, layer)
        if k is None:
            singles.append((name, dtype, shape))
        else:
            fams.setdefault(k[0], []).append((k[1], name, dtype, shape))
    items: list[dict] = []
    for name, dtype, shape in singles:
        items.append({"kind": "tensor", "name": name, "label": _label(name, layer), "dtype": dtype,
                      "shape": list(shape), "group": _component(name)})
    for tpl, mem in fams.items():
        if len(mem) < FAMILY_MIN:
            for _, name, dtype, shape in mem:
                items.append({"kind": "tensor", "name": name, "label": _label(name, layer),
                              "dtype": dtype, "shape": list(shape), "group": _component(name)})
            continue
        mem.sort(key=lambda m: m[0])
        idx = [m[0] for m in mem]
        fam = {"kind": "family", "template": tpl, "label": _label(tpl, layer), "count": len(mem),
               "first": idx[0], "last": idx[-1],
               "dtypes": list(dict.fromkeys(m[2] for m in mem)), "shape": list(mem[0][3]),
               "group": _component(mem[0][1])}
        if len(set(idx)) != len(idx) or not _runs(idx):
            fam["indices"] = idx
        items.append(fam)
    items.sort(key=lambda it: _GROUP_RANK[it["group"]])  # stable: keeps file order inside a group
    entry = {"layer": layer, "label": "Other" if layer is None else f"Layer {layer}", "items": items}
    if hidden:
        entry["hidden_aux"] = hidden
    return entry


def build_catalog(rows: list[tuple[str, str, tuple]], layer: int | None = None) -> dict:
    """Navigation tree from ``(name, dtype, shape)`` header rows. See module docs for the schema."""
    by_layer: dict[int | None, list] = {}
    for r in rows:
        by_layer.setdefault(layer_of(r[0]), []).append(r)
    if layer is not None:
        keys = [layer] if layer in by_layer else []
    else:
        keys = sorted((k for k in by_layer if k is not None)) + ([None] if None in by_layer else [])
    layers = [_layer_entry(k, by_layer[k]) for k in keys]
    total = sum(len(by_layer[k]) for k in keys)
    return {"tensor_count": total, "layers": layers}
