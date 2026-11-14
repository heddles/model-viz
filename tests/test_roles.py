import pytest

from model_viz.explain import FEATURES, LABELS
from model_viz.roles import describe_model, describe_tensor, explain_format, explain_pattern, glossary

LAGUNA = {"model_type": "laguna", "hidden_size": 3072, "num_layers": 48, "num_heads": 48, "num_kv_heads": 8,
          "head_dim": 128, "intermediate_size": 12288, "moe_intermediate_size": 1024, "num_experts": 256,
          "experts_per_tok": 10, "vocab_size": 100352, "quant_method": "compressed-tensors"}

NAMES = [
    ("model.layers.40.self_attn.q_proj.weight", [6144, 3072], "attention", "Query", 40, None),
    ("model.layers.2.self_attn.k_proj.weight", [1024, 3072], "attention", "Key", 2, None),
    ("model.layers.2.self_attn.v_proj.weight", [1024, 3072], "attention", "Value", 2, None),
    ("model.layers.2.self_attn.o_proj.weight", [3072, 6144], "attention", "Output projection", 2, None),
    ("model.layers.2.self_attn.q_norm.weight", [128], "norm", "Query norm", 2, None),
    ("model.layers.3.input_layernorm.weight", [3072], "norm", "Attention norm", 3, None),
    ("model.layers.3.post_attention_layernorm.weight", [3072], "norm", "Post-attention norm", 3, None),
    ("model.layers.3.pre_feedforward_layernorm.weight", [3072], "norm", "Pre-feed-forward", 3, None),
    ("model.norm.weight", [3072], "norm", "Final norm", None, None),
    ("model.layers.4.mlp.gate_proj.weight", [12288, 3072], "mlp", "Gate projection", 4, None),
    ("model.layers.4.mlp.up_proj.weight", [12288, 3072], "mlp", "Up projection", 4, None),
    ("model.layers.4.mlp.down_proj.weight", [3072, 12288], "mlp", "Down projection", 4, None),
    ("model.layers.37.mlp.gate.weight", [256, 3072], "router", "router", 37, None),
    ("model.layers.37.mlp.experts.5.down_proj.weight", [3072, 1024], "experts", "Expert 5 down", 37, 5),
    ("model.layers.37.mlp.experts.200.gate_proj.weight", [1024, 3072], "experts", "Expert 200 gate", 37, 200),
    ("model.layers.37.mlp.shared_expert.up_proj.weight", [1024, 3072], "shared_expert", "Shared expert up", 37, None),
    ("model.layers.37.mlp.experts.e_score_correction_bias", [256], "router", "bias", 37, None),
    ("model.embed_tokens.weight", [100352, 3072], "embedding", "Token embeddings", None, None),
    ("lm_head.weight", [100352, 3072], "output", "Output head", None, None),
    ("model.layers.37.mlp.experts.5.down_proj.weight_scale", [3072, 64], "quant_aux", "Quantization scales", 37, 5),
    ("blk.10.attn_q.weight", [6144, 3072], "attention", "Query", 10, None),
    ("blk.10.attn_k.weight", [1024, 3072], "attention", "Key", 10, None),
    ("blk.10.attn_output.weight", [3072, 6144], "attention", "Output projection", 10, None),
    ("blk.10.attn_norm.weight", [3072], "norm", "Attention norm", 10, None),
    ("blk.10.ffn_norm.weight", [3072], "norm", "Pre-feed-forward", 10, None),
    ("blk.10.ffn_gate.weight", [12288, 3072], "mlp", "Gate projection", 10, None),
    ("blk.10.ffn_down.weight", [3072, 12288], "mlp", "Down projection", 10, None),
    ("blk.10.ffn_gate_inp.weight", [256, 3072], "router", "router", 10, None),
    ("blk.10.ffn_down_exps.weight", [256, 3072, 1024], "experts", "stacked", 10, None),
    ("blk.10.ffn_up_shexp.weight", [1024, 3072], "shared_expert", "Shared expert up", 10, None),
    ("token_embd.weight", [100352, 3072], "embedding", "Token embeddings", None, None),
    ("output.weight", [100352, 3072], "output", "Output head", None, None),
    ("output_norm.weight", [3072], "norm", "Final norm", None, None),
    ("layers.7.attention.wq.weight", [4096, 4096], "attention", "Query", 7, None),
    ("layers.7.feed_forward.w2.weight", [4096, 14336], "mlp", "Down projection", 7, None),
]


@pytest.mark.parametrize("name,shape,comp,title,layer,expert", NAMES)
def test_names(name, shape, comp, title, layer, expert):
    d = describe_tensor(name, shape, "BF16", LAGUNA)
    assert d["component"] == comp, d
    assert title.lower() in d["title"].lower()
    assert d["layer"] == layer and d["expert"] == expert
    for k in ("what", "rows", "cols", "reading", "title"):
        assert isinstance(d[k], str) and d[k].strip()


def test_q_proj_groups_and_text():
    d = describe_tensor("model.layers.40.self_attn.q_proj.weight", [6144, 3072], "BF16", LAGUNA)
    assert d["row_groups"] == {"size": 128, "label": "head", "count": 48}
    assert "48 heads x 128" in d["rows"] and "3072" in d["cols"]
    k = describe_tensor("model.layers.1.self_attn.k_proj.weight", [1024, 3072], "BF16", LAGUNA)
    assert k["row_groups"] == {"size": 128, "label": "head", "count": 8}
    o = describe_tensor("model.layers.1.self_attn.o_proj.weight", [3072, 6144], "BF16", LAGUNA)
    assert o["col_groups"]["count"] == 48 and o["row_groups"] is None


def test_head_dim_inferred_without_config():
    d = describe_tensor("model.layers.0.self_attn.q_proj.weight", [4096, 4096], "BF16", None)
    assert d["row_groups"] == {"size": 128, "label": "head", "count": 32}
    assert describe_tensor("model.layers.0.self_attn.q_proj.weight", [100, 4096], "BF16", None)["row_groups"] is None


def test_experts_text():
    d = describe_tensor("model.layers.37.mlp.experts.5.down_proj.weight", [3072, 1024], "NVFP4", LAGUNA)
    assert "10 of 256" in d["what"]
    r = describe_tensor("model.layers.37.mlp.gate.weight", [256, 3072], "BF16", LAGUNA)
    assert "expert" in r["rows"].lower() and "256" in r["rows"]


def test_unknown_names_and_shapes_do_not_raise():
    for name in ("", "weird.tensor", "model.layers.x.foo", "model.layers.3.unknown.weight"):
        for shape in ([], [5], [3, 4], [2, 3, 4], None):
            d = describe_tensor(name, shape, "", None)
            assert d["component"] == "other" or d["component"] in ("norm", "attention")
            assert d["title"]


def Q(**kw):
    return describe_tensor("model.layers.40.self_attn.q_proj.weight", [6144, 3072], "BF16", LAGUNA)


def pat(kind, axis, indices, ranges=None, ratio=1.0, count=None):
    return {"kind": kind, "axis": axis, "indices": indices,
            "ranges": ranges if ranges is not None else [[i, i + 1] for i in indices],
            "ratio": ratio, "count": count if count is not None else len(indices)}


def test_col_high_headline():
    e = explain_pattern(pat("col_high", "col", [1845], ratio=1.7), Q(), LAGUNA)
    assert "1845" in e["headline"] and "1.7" in e["headline"]
    assert e["guide"] == "ridges" and e["confidence"] == "plausible"
    assert "activations" in e["meaning"]


def test_row_low_maps_to_head():
    e = explain_pattern(pat("row_low", "row", [3872], ratio=0.02), Q(), LAGUNA)
    assert "head 30" in e["headline"]
    e = explain_pattern(pat("row_low", "row", [3872, 290], [[3872, 3873], [290, 291]], 0.02), Q(), LAGUNA)
    assert "head 30" in e["headline"] and "head 2" in e["headline"]


def test_row_dead_whole_head_and_many_heads():
    e = explain_pattern(pat("row_dead", "row", [3840], [[3840, 3968]], 0.0, 128), Q(), LAGUNA)
    assert "3840-3967" in e["headline"] and "head 30 of 48" in e["headline"]
    rngs = [[0, 128], [256, 384], [512, 640], [768, 896]]
    e = explain_pattern(pat("row_low", "row", [], rngs, 0.1, 512), Q(), LAGUNA)
    assert e["headline"].startswith("4 query heads")


def test_router_row_is_expert():
    r = describe_tensor("model.layers.37.mlp.gate.weight", [256, 3072], "BF16", LAGUNA)
    e = explain_pattern(pat("row_low", "row", [100], ratio=0.62), r, LAGUNA)
    assert "Expert 100" in e["headline"] and "less often" in e["meaning"]
    assert e["confidence"] == "not known"


KINDS = ["col_high", "row_high", "col_low", "row_low", "col_dead", "row_dead", "discrete_levels", "heavy_tail",
         "sparse", "row_block_structure", "mystery", ""]
ROLES = [("model.layers.40.self_attn.q_proj.weight", [6144, 3072]), ("model.layers.40.self_attn.v_proj.weight", [1024, 3072]),
         ("model.layers.40.self_attn.o_proj.weight", [3072, 6144]), ("model.layers.3.mlp.down_proj.weight", [3072, 12288]),
         ("model.layers.3.mlp.up_proj.weight", [12288, 3072]), ("model.layers.37.mlp.gate.weight", [256, 3072]),
         ("model.embed_tokens.weight", [100352, 3072]), ("zzz", [3, 3])]


def test_every_pattern_is_valid():
    for kind in KINDS:
        for axis in ("row", "col", None):
            for name, shape in ROLES:
                role = describe_tensor(name, shape, "BF16", LAGUNA)
                for p in (pat(kind, axis, [5]), pat(kind, axis, [5, 200, 3000], [[5, 6], [200, 328]], 0.3, 129),
                          pat(kind, axis, [], [], None, 0)):
                    e = explain_pattern(p, role, LAGUNA)
                    assert e["confidence"] in LABELS, (kind, e)
                    assert e["guide"] is None or e["guide"] in FEATURES
                    assert e["headline"].strip() and len(e["headline"]) <= 110, e["headline"]
                    assert e["meaning"].strip()


def test_unknown_kind_is_generic():
    e = explain_pattern({"kind": "mystery"}, {}, None)
    assert e["confidence"] == "not known" and "mystery" in e["headline"]
    assert explain_pattern({}, {}, None)["headline"]
    assert explain_pattern(None, None, None)["headline"]  # type: ignore[arg-type]


def test_formats():
    for dt in ("BF16", "F16", "F32", "F8_E4M3", "NVFP4", "MXFP8", "Q8_0", "Q4_0", "Q4_K", "Q4_K_M", "Q5_K", "Q6_K",
               "Q2_K", "Q3_K", "IQ2_XS", "U8", "weird", "", None):
        e = explain_format(dt, None)
        assert e["confidence"] in LABELS and e["headline"].strip() and e["meaning"].strip()
    assert "16" in explain_format("U8", {"quant_method": "nvfp4"})["headline"]
    assert "every 32" in explain_format("Q4_K", None)["meaning"]
    assert explain_format("weird", None)["confidence"] == "not known"
    assert explain_format("MXFP8", None)["headline"].startswith("MXFP8")


def test_model_description():
    m = describe_model(LAGUNA, "safetensors, NVFP4", 66721)
    assert m["title"] == "Laguna (MoE) · 48 layers · hidden 3072"
    facts = dict(map(tuple, m["facts"]))
    assert facts["Experts"] == "256 per layer, 10 active per token"
    assert facts["Attention"] == "48 query heads, 8 KV heads, 128 per head"
    assert facts["Tensors"] == "66,721" and facts["Format"] == "safetensors, NVFP4"
    assert m["what"]
    none = describe_model(None, "gguf", 3)
    assert none["title"] and [f[0] for f in none["facts"]] == ["Format", "Tensors"]


def test_glossary():
    g = glossary()
    assert 15 <= len(g) <= 25
    for term in ("RMS", "hidden channel", "residual stream", "router", "symlog", "kurtosis"):
        assert term in g
    assert all(isinstance(v, str) and 0 < len(v.split()) <= 30 for v in g.values())


def test_norm_patterns_talk_about_channels_and_gains():
    role = describe_tensor("model.layers.3.input_layernorm.weight", [3072], "BF16", LAGUNA)
    e = explain_pattern(pat("col_high", "col", [354, 1828], [[354, 355], [1828, 1829]], 1.6, 2), role, LAGUNA)
    assert e["headline"] == "Channels 354 and 1828 have 1.6x the typical gain"
    assert "amplified" in e["meaning"] and "outlier dimension" in e["meaning"]
    assert e["confidence"] == "plausible"
    text = (e["headline"] + e["meaning"]).lower()
    assert "row" not in text and "column" not in text and "input feature" not in text
    one = explain_pattern(pat("col_high", "col", [7], [[7, 8]], 3.0, 1), role, LAGUNA)
    assert one["headline"] == "Channel 7 has 3.0x the typical gain"
    low = explain_pattern(pat("col_low", "col", [9], [[9, 10]], 0.1, 1), role, LAGUNA)
    assert "gain" in low["headline"] and "input feature" not in low["meaning"]


def test_one_dimensional_non_norm_uses_channels_too():
    role = describe_tensor("model.layers.37.mlp.experts.e_score_correction_bias", [256], "F32", LAGUNA)
    assert role["ndim"] == 1
    e = explain_pattern(pat("col_high", "col", [3], [[3, 4]], 2.0, 1), role, LAGUNA)
    assert "Channel 3" in e["headline"] and "input feature" not in e["meaning"]
