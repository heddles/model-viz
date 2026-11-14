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

THIS FILE IS A STUB: the signatures and return shapes are the contract; the bodies are
placeholders to be replaced.
"""

from __future__ import annotations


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
    return {"title": name, "component": "other", "layer": None, "expert": None,
            "what": "", "rows": "rows", "cols": "columns", "row_groups": None,
            "col_groups": None, "reading": ""}


def explain_pattern(pattern: dict, role: dict, config: dict | None) -> dict:
    """Explain one detected pattern (see model_viz.inspect for the pattern schema).

    Returns {"headline": str, "meaning": str, "confidence": str (a LABELS value),
             "guide": str | None (an /guide#... anchor or None)}
    """
    return {"headline": pattern.get("kind", ""), "meaning": "", "confidence": "not known", "guide": None}


def explain_format(dtype: str, quant: dict | None) -> dict:
    """What the storage format means for the picture (BF16, FP8, NVFP4, MXFP8, GGUF Q4_K...).

    Returns {"headline": str, "meaning": str, "confidence": str}
    """
    return {"headline": dtype, "meaning": "", "confidence": "not known"}


def describe_model(config: dict | None, fmt: str, tensor_count: int) -> dict:
    """Model summary for the page header.

    Returns {"title": str, "facts": [[label, value_str], ...], "what": str}
    """
    return {"title": "", "facts": [], "what": ""}


def glossary() -> dict[str, str]:
    """Short definitions for hover help: {"RMS": "...", "hidden channel": "...", ...}."""
    return {}
