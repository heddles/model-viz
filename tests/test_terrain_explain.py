import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from model_viz.explain import FEATURES, LABELS
from model_viz.server import make_server
from model_viz.terrain_explain import MAX_HEADLINE, explain_terrain
from tests.test_fingerprint import write_st

HIDDEN, BINS = 64, 8


def terrain(levels, norms=None, summary=None):
    heights = [[float(lv)] * BINS for lv in levels]
    return {"hidden": HIDDEN, "bins": BINS, "layers": list(range(len(levels))), "heights": heights,
            "norms": norms if norms is not None else [None] * len(levels),
            "summary": summary or {"median": float(np.median(levels)), "roughness": 0.0,
                                   "depth_trend": 0.0, "ridges": [], "steps": [], "norm_ridges": []}}


def laguna_rows(n):
    rows = []
    for L in range(n):
        p = f"model.layers.{L}"
        rows.append((f"{p}.self_attn.q_proj.weight", "BF16", (HIDDEN, HIDDEN)))
        if L == 0:
            rows.append((f"{p}.mlp.gate_proj.weight", "BF16", (HIDDEN * 4, HIDDEN)))
        else:
            dt = "BF16" if L >= n - 2 else "NVFP4"
            for e in range(2):
                rows.append((f"{p}.mlp.experts.{e}.up_proj.weight", dt, (HIDDEN * 4, HIDDEN)))
    return rows


def laguna_raw(n):
    return {"model_type": "laguna", "layer_types": ["full_attention" if i % 4 == 0 else "sliding_attention"
                                                    for i in range(n)],
            "mlp_only_layers": [0], "num_attention_heads_per_layer": [48 if i % 4 == 0 else 72 for i in range(n)],
            "intermediate_size": 256, "moe_intermediate_size": 64, "num_experts": 2}


def test_laguna_like():
    n = 12
    levels = [-1.68] + [-1.51] * (n - 1)
    t = terrain(levels)
    cfg = {"model_type": "laguna", "intermediate_size": 256, "moe_intermediate_size": 64, "num_experts": 2}
    out = explain_terrain(t, cfg, laguna_rows(n), laguna_raw(n))
    kinds = {x["kind"]: x for x in out["notable"]}
    assert {"edge_layer", "group_difference"} <= set(kinds)
    assert kinds["edge_layer"]["value"] == pytest.approx(-32.4, abs=0.5)
    gd = kinds["group_difference"]
    assert gd["layers"] == [0] and "dense-MLP" in gd["headline"] and "11 MoE" in gd["headline"]
    assert gd["value"] == pytest.approx(-32.4, abs=0.5)
    l0, l1, l4, l11 = (out["layers"][i] for i in (0, 1, 4, 11))
    assert l0["kind"] == {"mlp": "dense", "attention": "full", "heads": 48, "storage": "BF16"}
    assert l1["kind"]["mlp"] == "moe" and l1["kind"]["attention"] == "sliding" and l1["kind"]["storage"] == "NVFP4"
    assert l4["kind"]["attention"] == "full" and l11["kind"]["storage"] == "BF16"
    assert "dense MLP" in l0["tags"] and "BF16 experts" in l11["tags"]
    assert out["kinds_legend"]["mlp"] == ["dense", "moe"] and set(out["kinds_legend"]["storage"]) == {"NVFP4", "BF16"}
    assert out["norm_offset"] == 0 and out["scale"]["median_log10"] == pytest.approx(-1.51)


def test_config_only_kinds():
    out = explain_terrain(terrain([-1.6, -1.5, -1.5]), None, [], {"mlp_only_layers": [0], "num_experts": 8,
                                                                  "layer_types": ["full_attention"] * 3})
    assert [r["kind"]["mlp"] for r in out["layers"]] == ["dense", "moe", "moe"]
    assert out["layers"][0]["kind"]["storage"] is None


def test_norm_trend_and_gain():
    n = 10
    gains = np.geomspace(0.02, 0.6, n)
    t = terrain([-1.5] * n, norms=[[float(np.log10(g))] * BINS for g in gains])
    out = explain_terrain(t, {"model_type": "llama"}, [], None)
    nt = next(x for x in out["notable"] if x["kind"] == "norm_trend")
    assert "grow 30x from layer 0 to layer 9" in nt["headline"]
    assert out["layers"][0]["norm_gain"] == pytest.approx(0.02)
    assert not any(x["kind"] == "flat" for x in out["notable"])


@pytest.mark.parametrize("mtype,offset", [("gemma", 1), ("gemma2", 1), ("gemma3", 1), ("gemma3_text", 1),
                                          ("recurrent_gemma", 1), ("gemma3n", 0), ("gemma4", 0),
                                          ("gemma4_text", 0), ("llama", 0)])
def test_gemma_offset(mtype, offset):
    """Gemma 1-3 store norm weights as offsets from 1; Gemma 3n and 4 store the gain itself."""
    t = terrain([-1.8] * 4, norms=[[float(np.log10(0.5))] * BINS] * 4)
    out = explain_terrain(t, {"model_type": mtype}, [], None)
    assert out["norm_offset"] == offset
    assert out["layers"][0]["norm_gain"] == pytest.approx(1.5 if offset else 0.5)


def test_flat():
    out = explain_terrain(terrain([-1.5, -1.505, -1.495, -1.5]), None, [], None)
    assert [x["kind"] for x in out["notable"]] == ["flat"]
    assert "All 4 layers are within +-" in out["notable"][0]["headline"]


def test_step_ridge_depth():
    summary = {"median": -1.5, "roughness": 0.1, "depth_trend": 0.2,
               "ridges": [{"bins": [0, 1], "channels": [0, 16], "height": 0.3,
                           "roles": {"ffn_down": 0.9, "attn_o": 0.1}, "layers": [1, 2]}],
               "steps": [{"after_layer": 2, "before_layer": 3, "jump": 0.2}],
               "norm_ridges": [{"bins": [2, 2], "channels": [16, 24], "height": 0.4}]}
    out = explain_terrain(terrain([-1.5] * 6, summary=summary), None, [], None)
    kinds = [x["kind"] for x in out["notable"]]
    assert {"depth_trend", "ridge", "norm_ridge", "step"} <= set(kinds)
    ridge = next(x for x in out["notable"] if x["kind"] == "ridge")
    assert ridge["channels"] == [0, 16] and "ffn_down" in ridge["meaning"]


def test_labels_guides_and_lengths():
    n = 12
    summary = {"median": -1.5, "roughness": 0.1, "depth_trend": 0.2, "steps": [],
               "ridges": [{"bins": [0, 1], "channels": [0, 16], "height": 0.3, "roles": {}, "layers": []}],
               "norm_ridges": []}
    t = terrain([-1.68] + [-1.51] * (n - 1), norms=[[float(np.log10(g))] * BINS for g in np.geomspace(.02, .6, n)],
                summary=summary)
    out = explain_terrain(t, {}, laguna_rows(n), laguna_raw(n))
    assert 1 <= len(out["notable"]) <= 8
    for x in out["notable"]:
        assert x["confidence"] in LABELS
        assert x["guide"] is None or x["guide"] in FEATURES
        assert len(x["headline"]) <= MAX_HEADLINE and x["meaning"]
    json.dumps(out)


def test_empty_terrain():
    out = explain_terrain({"layers": [], "heights": [], "note": "No terrain: x"}, None, [], None)
    assert out["notable"] == [] and "No terrain" in out["overview"]["what"]


@pytest.fixture
def srv(tmp_path):
    s = make_server(tmp_path, 0)
    th = threading.Thread(target=s.serve_forever, daemon=True)
    th.start()
    yield tmp_path, f"http://127.0.0.1:{s.server_address[1]}/api/models/"
    s.shutdown()
    s.server_close()
    th.join(5)


def get(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_endpoint(srv):
    d, base = srv
    rng = np.random.default_rng(0)
    tensors = []
    for L in range(3):
        s = 0.05 * (0.5 if L == 0 else 1.0)
        tensors.append((f"model.layers.{L}.mlp.down_proj.weight", rng.normal(0, s, (16, 32))))
        tensors.append((f"model.layers.{L}.mlp.up_proj.weight", rng.normal(0, s, (32, 16))))
        tensors.append((f"model.layers.{L}.input_layernorm.weight", np.full(16, 0.3 * (L + 1))))
    tensors.append(("model.embed_tokens.weight", rng.normal(0, 0.05, (40, 16))))
    write_st(d / "m.safetensors", tensors)
    st, body = get(base + "m/terrain/explain")
    assert st == 200
    assert set(body) >= {"overview", "scale", "layers", "kinds_legend", "notable", "norm_offset"}
    assert [r["layer"] for r in body["layers"]] == [0, 1, 2]
    assert body["layers"][0]["rel_pct"] < -20
    assert get(base + "m/terrain/explain")[1] == body
    assert get(base + "nope/terrain/explain")[0] == 404


def test_small_but_consistent_group_difference():
    """Gemma-4-like: every 6th layer is full attention and sits ~3% lower; the rest are flat."""
    n = 30
    full = set(range(5, n, 6))
    lv = [-1.81 + (-0.013 if i in full else 0.0) + (0.002 if i % 2 else -0.002) for i in range(n)]
    types = ["full_attention" if i in full else "sliding_attention" for i in range(n)]
    out = explain_terrain(terrain(lv), {"model_type": "x"}, [], {"layer_types": types})
    g = [x for x in out["notable"] if x["kind"] == "group_difference"]
    assert g and g[0]["layers"] == sorted(full) and g[0]["value"] < 0
    assert "every 6th layer, 5-29" in g[0]["headline"] and not g[0]["headline"].endswith("…")


def test_small_inconsistent_group_difference_is_ignored():
    n = 30
    full = set(range(5, n, 6))
    lv = [-1.81 + ((-0.03 if i in (5, 11) else 0.02) if i in full else 0.0) for i in range(n)]
    types = ["full_attention" if i in full else "sliding_attention" for i in range(n)]
    out = explain_terrain(terrain(lv), {"model_type": "x"}, [], {"layer_types": types})
    assert not [x for x in out["notable"] if x["kind"] == "group_difference"]
