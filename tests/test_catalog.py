import json
import struct
import time

from model_viz.catalog import build_catalog, model_config


def _rows(layers=2, experts=256):
    rows = []
    for L in range(layers):
        p = f"model.layers.{L}"
        rows += [(f"{p}.self_attn.q_proj.weight", "BF16", (64, 32)),
                 (f"{p}.self_attn.k_proj.weight", "BF16", (16, 32)),
                 (f"{p}.input_layernorm.weight", "BF16", (32,)),
                 (f"{p}.mlp.gate.weight", "BF16", (experts, 32)),
                 (f"{p}.mlp.shared_expert.up_proj.weight", "BF16", (8, 32)),
                 (f"{p}.self_attn.q_proj.input_global_scale", "F32", ()),
                 (f"{p}.self_attn.q_proj.weight_scale_2", "F32", (1,))]
        for e in range(experts):
            for w in ("gate_proj", "up_proj", "down_proj"):
                rows.append((f"{p}.mlp.experts.{e}.{w}.weight", "NVFP4", (8, 32)))
    rows += [("model.embed_tokens.weight", "BF16", (100, 32)), ("model.norm.weight", "BF16", (32,)),
             ("lm_head.weight", "BF16", (100, 32))]
    return rows


def test_families_and_groups():
    cat = build_catalog(_rows(layers=2))
    assert [l["layer"] for l in cat["layers"]] == [0, 1, None]
    assert cat["layers"][2]["label"] == "Other"
    l0 = cat["layers"][0]
    assert l0["label"] == "Layer 0" and l0["hidden_aux"] == 2
    fams = [i for i in l0["items"] if i["kind"] == "family"]
    assert len(fams) == 3
    f = next(i for i in fams if "down_proj" in i["template"])
    assert f["template"] == "model.layers.0.mlp.experts.{E}.down_proj.weight"
    assert f["label"] == "experts.{E}.down_proj"
    assert (f["count"], f["first"], f["last"], f["dtypes"], f["shape"], f["group"]) == (
        256, 0, 255, ["NVFP4"], [8, 32], "experts")
    assert "indices" not in f
    plain = [i for i in l0["items"] if i["kind"] == "tensor"]
    names = {i["name"] for i in plain}
    assert not any("global_scale" in n or "weight_scale_2" in n for n in names)
    order = ["attention", "norm", "router", "shared_expert", "experts"]
    groups = [i["group"] for i in l0["items"] if i["group"] in order]
    assert groups == sorted(groups, key=order.index)
    by = {i["name"]: i["group"] for i in plain}
    assert by["model.layers.0.mlp.gate.weight"] == "router"
    assert by["model.layers.0.mlp.shared_expert.up_proj.weight"] == "shared_expert"
    other = {i["name"]: i["group"] for i in cat["layers"][2]["items"]}
    assert other == {"model.embed_tokens.weight": "embedding", "model.norm.weight": "norm",
                     "lm_head.weight": "output"}
    assert cat["tensor_count"] == len(_rows(layers=2))


def test_noncontiguous_indices_and_small_sets():
    rows = [(f"model.layers.3.mlp.experts.{e}.up_proj.weight", "BF16", (4, 4)) for e in range(0, 20, 2)]
    rows += [(f"model.layers.3.x.{e}.w", "BF16", (4,)) for e in range(7)]
    items = build_catalog(rows)["layers"][0]["items"]
    fam = [i for i in items if i["kind"] == "family"]
    assert len(fam) == 1 and fam[0]["indices"] == list(range(0, 20, 2)) and fam[0]["last"] == 18
    assert sum(1 for i in items if i["kind"] == "tensor") == 7


def test_layer_filter():
    cat = build_catalog(_rows(layers=3, experts=8), layer=1)
    assert [l["layer"] for l in cat["layers"]] == [1]
    assert cat["tensor_count"] == sum(1 for r in _rows(3, 8) if ".layers.1." in r[0])
    assert build_catalog(_rows(2, 8), layer=99)["layers"] == []


def test_fast_on_70k_names():
    rows = _rows(layers=48, experts=256)
    rows += [(f"model.layers.{L}.mlp.experts.{e}.gate_proj.weight_scale", "F8_E4M3", (8, 2))
             for L in range(48) for e in range(256)]  # per-expert scale tensors, as in raw NVFP4 files
    assert len(rows) > 49000
    rows += rows[:25000]  # pad to ~70k (duplicates are fine for timing)
    assert len(rows) > 70000
    t = time.perf_counter()
    cat = build_catalog(rows)
    assert time.perf_counter() - t < 0.3
    assert len(cat["layers"]) == 49


def test_hf_config_and_aliases(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "moe", "architectures": ["XForCausalLM"], "hidden_size": 3072,
        "num_hidden_layers": 48, "num_attention_heads": 24, "num_key_value_heads": 8,
        "n_routed_experts": 256, "num_experts_per_tok": 8, "vocab_size": 1000,
        "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"}}))
    cfg = model_config(tmp_path / "m.safetensors")
    assert cfg["num_layers"] == 48 and cfg["num_experts"] == 256 and cfg["head_dim"] == 128
    assert cfg["experts_per_tok"] == 8 and cfg["quant_method"] == "compressed-tensors"
    assert cfg["architectures"] == ["XForCausalLM"] and cfg["num_kv_heads"] == 8
    assert cfg["intermediate_size"] is None
    (tmp_path / "config.json").write_text(json.dumps({"n_layer": 12, "n_head": 4, "n_embd": 64,
                                                      "num_local_experts": 4}))
    cfg = model_config(tmp_path / "m.safetensors")
    assert (cfg["num_layers"], cfg["num_heads"], cfg["hidden_size"], cfg["num_experts"]) == (12, 4, 64, 4)


def test_bad_config(tmp_path):
    p = tmp_path / "m.safetensors"
    assert model_config(p) is None
    (tmp_path / "config.json").write_text("[1]")
    assert model_config(p) is None
    (tmp_path / "config.json").write_text("{" + " " * (3 << 20))
    assert model_config(p) is None
    (tmp_path / "config.json").write_text("{not json")
    assert model_config(p) is None


def _kv(key, vtype, payload):
    k = key.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", vtype) + payload


def test_gguf_config(tmp_path):
    s = b"llama"
    kvs = [_kv("general.architecture", 8, struct.pack("<Q", len(s)) + s),
           _kv("llama.block_count", 4, struct.pack("<I", 32)),
           _kv("llama.embedding_length", 4, struct.pack("<I", 4096)),
           _kv("llama.attention.head_count", 4, struct.pack("<I", 32)),
           _kv("llama.attention.head_count_kv", 4, struct.pack("<I", 8)),
           _kv("llama.expert_count", 4, struct.pack("<I", 4)),
           _kv("llama.expert_used_count", 4, struct.pack("<I", 2)),
           _kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 1) + struct.pack("<Q", 1) + b"a")]
    (tmp_path / "m.gguf").write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))
    cfg = model_config(tmp_path / "m.gguf")
    assert cfg["model_type"] == "llama" and cfg["num_layers"] == 32 and cfg["hidden_size"] == 4096
    assert cfg["head_dim"] == 128 and cfg["num_kv_heads"] == 8 and cfg["num_experts"] == 4
    assert cfg["experts_per_tok"] == 2
    (tmp_path / "bad.gguf").write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 5))
    assert model_config(tmp_path / "bad.gguf") is None
