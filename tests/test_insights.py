"""Static weight diagnostics: spectrum (HTSR), attention heads, feed-forward memories, outliers, and the API."""
import json
import threading
import urllib.error

import numpy as np
import pytest

from model_viz import insights as I
from model_viz import roles
from model_viz.server import make_server
from tests.test_server import raw, write_st

RNG = np.random.default_rng(7)


def _decaying(d, p, n=None):
    """A d x d matrix with singular values i^-p."""
    u = np.linalg.qr(RNG.standard_normal((d, d)))[0]
    v = np.linalg.qr(RNG.standard_normal((d, d)))[0]
    return ((u * np.arange(1, d + 1.0) ** -p) @ v.T).astype(np.float32)


# ---- spectrum ---------------------------------------------------------------------------------------------------

def test_eigenvalues_match_numpy_svd():
    w = RNG.standard_normal((300, 120)).astype(np.float32)
    e = I.eigenvalues(w)
    ref = np.linalg.svd(w.astype(np.float64), compute_uv=False) ** 2
    assert e["exact"] and np.allclose(e["lam"], ref, rtol=1e-3)
    assert I.eigenvalues(w.T.copy())["lam"].shape == (120,)          # the smaller side, whichever orientation
    assert abs(e["fro2"] - float(np.sum(w.astype(np.float64) ** 2))) < 1e-3 * e["fro2"]


def test_rank_measures_on_known_spectra():
    sp = I.spectral(np.eye(64, dtype=np.float32))
    assert sp["stable_rank"] == pytest.approx(64) and sp["effective_rank"] == pytest.approx(64, rel=1e-6)
    assert sp["capacity_used"] == pytest.approx(1.0) and sp["top10_energy"] == pytest.approx(7 / 64)
    one = np.outer(RNG.standard_normal(40), RNG.standard_normal(40)).astype(np.float32)
    sp = I.spectral(one)
    assert sp["stable_rank"] == pytest.approx(1, abs=1e-3) and sp["effective_rank"] == pytest.approx(1, abs=0.05)
    assert sp["top10_energy"] == pytest.approx(1, abs=1e-3)


def test_alpha_recovers_a_planted_power_law():
    for alpha in (2.5, 3.5):
        x = (1 - RNG.random(3000)) ** (-1.0 / (alpha - 1))            # continuous power law, xmin = 1
        fit = I.fit_alpha(x)
        assert abs(fit["alpha"] - alpha) < 0.35 and fit["n_tail"] >= 10, (alpha, fit)


def test_alpha_of_a_matrix_with_a_power_law_spectrum():
    # singular values i^-0.6 -> eigenvalues i^-1.2 -> density exponent 1 + 1/1.2
    sp = I.spectral(_decaying(256, 0.6))
    assert sp["alpha"]["alpha"] == pytest.approx(1 + 1 / 1.2, abs=0.2) and sp["regime"]["id"] == "over_concentrated"


def test_random_matrix_is_under_structured_and_has_no_directions_above_noise():
    sp = I.spectral(RNG.standard_normal((512, 512)).astype(np.float32))
    assert sp["alpha"]["alpha"] > 5.0 and sp["regime"]["id"] in ("under_structured", "weakly_correlated")
    assert sp["above_noise"] <= 1 and sp["effective_rank"] > 0.5 * 512


def test_learned_structure_stands_above_the_noise_edge():
    w = RNG.standard_normal((256, 256)).astype(np.float32) * 0.02
    for s in (3.0, 2.0, 1.5):                                        # three strong directions on top of noise
        w += s * np.outer(RNG.standard_normal(256), RNG.standard_normal(256)).astype(np.float32) / 16
    sp = I.spectral(w)
    assert sp["above_noise"] >= 3 and sp["stable_rank"] < 5


def test_randomized_path_agrees_with_exact_on_the_top():
    d = 1100                                                          # above EXACT_DIM
    w = _decaying(d, 0.8)
    e = I.eigenvalues(w)
    assert not e["exact"] and len(e["lam"]) == d
    ref = np.linalg.svd(w.astype(np.float64), compute_uv=False) ** 2
    assert np.allclose(e["lam"][:20], ref[:20], rtol=0.03)
    assert abs(e["lam"].sum() - ref.sum()) < 1e-3 * ref.sum()          # the rest of the energy is kept
    sp = I.spectral(w)
    assert sp["exact"] is False and "randomized" in sp["method"] and 1 <= sp["stable_rank"] < d


def test_spectral_skips_what_it_cannot_say():
    assert I.spectral(np.ones(10, np.float32)) is None
    assert I.spectral(np.ones((4, 4), np.float32)) is None            # smaller side under MIN_SPECTRUM_DIM
    assert I.spectral(np.zeros((16, 16), np.float32)) is None
    assert "alpha" not in I.spectral(RNG.standard_normal((20, 20)).astype(np.float32))   # too small for a tail fit
    assert I.fit_alpha(np.arange(1, 8.0)) is None


@pytest.mark.parametrize("alpha,rid", [(1.2, "over_concentrated"), (2.0, "well_correlated"), (4.0, "well_correlated"),
                                       (4.01, "weakly_correlated"), (6.0, "weakly_correlated"), (6.5, "under_structured")])
def test_alpha_regimes(alpha, rid):
    assert I.alpha_regime(alpha)["id"] == rid
    assert I.alpha_regime(None) is None and I.alpha_regime(float("nan")) is None


def test_noise_edge_formula():
    assert I.noise_edge_sigma((100, 400), 100 * 400 * 0.25) == pytest.approx(0.5 * (10 + 20))


# ---- roles -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name,nd,kind", [
    ("model.layers.3.self_attn.q_proj.weight", 2, "q"), ("blk.3.attn_k.weight", 2, "k"),
    ("model.layers.3.self_attn.v_proj.weight", 2, "v"), ("model.layers.3.self_attn.o_proj.weight", 2, "o"),
    ("blk.3.attn_output.weight", 2, "o"), ("model.layers.3.mlp.gate_proj.weight", 2, "gate"),
    ("blk.3.ffn_up.weight", 2, "up"), ("model.layers.3.mlp.down_proj.weight", 2, "down"),
    ("blk.3.ffn_down.weight", 2, "down"), ("model.embed_tokens.weight", 2, "embed"),
    ("model.layers.3.input_layernorm.weight", 1, "norm"), ("model.layers.3.mlp.experts.4.down_proj.weight", 2, "experts"),
    ("something.weight", 2, "matrix")])
def test_kind_of(name, nd, kind):
    assert I.kind_of(name, nd) == kind


# ---- attention heads (MHA and GQA) ------------------------------------------------------------------------------

def _heads_matrix(nh, hd, hidden, boost=None, axis=0):
    w = RNG.normal(0, 0.02, (nh * hd, hidden)).astype(np.float32)
    if boost is not None:
        w[boost * hd:(boost + 1) * hd] *= 3
    return w if axis == 0 else w.T.copy()


def test_heads_mha_q_proj_finds_the_strong_head():
    w = _heads_matrix(8, 16, 64, boost=5)
    h = I.heads(w, {"size": 16, "count": 8, "label": "head"}, 0, {"num_heads": 8, "num_kv_heads": 8}, "q")
    assert h["count"] == 8 and h["strongest"] == 5 and h["label"] == "head" and not h["gqa"]
    assert h["heads"][5]["rel_rms"] == pytest.approx(3.0, rel=0.1)
    assert sum(x["share"] for x in h["heads"]) == pytest.approx(1.0) and h["axis"] == "rows"


def test_heads_gqa_k_proj_has_kv_heads_and_group_size():
    w = _heads_matrix(2, 16, 64, boost=1)                           # 2 KV heads
    h = I.heads(w, {"size": 16, "count": 2}, 0, {"num_heads": 8, "num_kv_heads": 2}, "k")
    assert h["gqa"] and h["label"] == "KV head" and h["group"] == 4 and h["strongest"] == 1 and h["quietest"] == 0


def test_heads_o_proj_splits_columns():
    w = _heads_matrix(8, 16, 64, boost=2, axis=1)                   # [hidden, nh*hd]: heads are column blocks
    h = I.heads(w, {"size": 16, "count": 8}, 1, {"num_heads": 8, "num_kv_heads": 8}, "o")
    assert h["axis"] == "columns" and h["strongest"] == 2


def test_heads_refuses_a_group_that_does_not_fit():
    assert I.heads(np.ones((30, 8), np.float32), {"size": 16, "count": 2}, 0, None, "q") is None
    assert I.heads(np.ones((16, 8), np.float32), {"size": 16, "count": 1}, 0, None, "q") is None


def test_compute_uses_role_groups_for_attention():
    w = _heads_matrix(4, 16, 64, boost=3)
    role = roles.describe_tensor("model.layers.1.self_attn.q_proj.weight", list(w.shape), "F32",
                                 {"hidden_size": 64, "num_heads": 4, "num_kv_heads": 4, "head_dim": 16})
    out = I.compute(w, "model.layers.1.self_attn.q_proj.weight", role, {"num_heads": 4, "num_kv_heads": 4})
    assert out["structure"]["type"] == "heads" and out["structure"]["strongest"] == 3 and out["spectral"]


# ---- feed-forward key-value memories ----------------------------------------------------------------------------

def test_memory_up_proj_rows_are_key_neurons():
    w = RNG.normal(0, 0.02, (200, 32)).astype(np.float32)           # [d_ff, d_model]
    w[7] = 0.0                                                       # a dead key neuron
    w[40] *= 8                                                       # a dominant one
    w[:, 3] *= 6                                                     # a hot input channel
    m = I.memory(w, "up")
    assert "key neurons" in m["neuron_role"] and "input channels" in m["channel_role"] and m["neurons"] == 200
    assert 7 in m["dead"]["examples"] and m["dead"]["count"] >= 1 and m["top_neurons"][0]["index"] == 40
    assert m["hot_channels"][0]["index"] == 3 and m["hot_channel_count"] >= 1
    assert len(m["neuron_curve"]) <= 100 and m["neuron_curve"][0] >= m["neuron_curve"][-1]


def test_memory_down_proj_columns_are_value_vectors():
    w = RNG.normal(0, 0.02, (32, 200)).astype(np.float32)           # [d_model, d_ff]
    w[:, 9] *= 10                                                    # one value vector writes loudly
    w[2] *= 5                                                        # one output channel is hot
    m = I.memory(w, "down")
    assert "value vectors" in m["neuron_role"] and "output channels" in m["channel_role"] and m["neurons"] == 200
    assert m["top_neurons"][0]["index"] == 9 and m["hot_channels"][0]["index"] == 2


def test_memory_only_for_feed_forward_matrices():
    assert I.memory(np.ones((8, 8), np.float32), "q") is None and I.memory(np.ones(8, np.float32), "down") is None


# ---- outliers, super weights, quantization ----------------------------------------------------------------------

def test_outliers_report_exact_coordinates():
    w = RNG.normal(0, 0.02, (128, 64)).astype(np.float32)
    w[17, 41] = -1.5
    o = I.outliers(w, "matrix")
    s = o["spikes"][0]
    assert (s["row"], s["col"]) == (17, 41) and s["value"] == pytest.approx(-1.5) and s["isolated"]
    assert s["ratio_rms"] > 50 and o["max"] == pytest.approx(1.5) and len(o["spikes"]) == I.TOP_SPIKES
    assert o["super_weight"] is None                                  # only down_proj tensors get that flag


def test_super_weight_candidate_only_for_an_isolated_spike_in_down_proj():
    w = RNG.normal(0, 0.02, (64, 256)).astype(np.float32)
    w[11, 133] = 3.0
    sw = I.outliers(w, "down")["super_weight"]
    assert sw and (sw["row"], sw["col"]) == (11, 133) and sw["ratio_rms"] >= 20
    assert I.outliers(w, "up")["super_weight"] is None
    w2 = RNG.normal(0, 0.02, (64, 256)).astype(np.float32)           # no spike: nothing to flag
    assert I.outliers(w2, "down")["super_weight"] is None
    w3 = w2.copy()
    w3[11, :] *= 40                                                  # a whole loud row is a stripe, not an isolated weight
    assert I.outliers(w3, "down")["super_weight"] is None


def test_quantization_heuristic_numbers_and_verdicts():
    g = RNG.normal(0, 0.02, (256, 256)).astype(np.float32)
    q = I.outliers(g, "matrix")["quant"]
    assert q["step4_over_rms"] == pytest.approx(q["max_over_rms"] / 7) and q["step8_over_rms"] == pytest.approx(q["max_over_rms"] / 127)
    assert 0.8 < q["tail_vs_bell"] < 1.3                              # a bell curve is, by construction, about 1
    assert q["verdict4"] == "low" and q["verdict8"] == "low" and q["kurtosis"] < 1
    g[3, 3] = 2.0                                                    # one weight 100x the typical size
    q = I.outliers(g, "matrix")["quant"]
    assert q["verdict4"] == "high" and q["verdict8"] == "high" and q["max_over_p999"] > 20 and q["kurtosis"] > 5
    mid = RNG.normal(0, 0.02, (256, 256)).astype(np.float32)
    mid[0, 0] = 0.02 * 12                                            # 12 sigma: heavier than a bell curve, not extreme
    q = I.outliers(mid, "matrix")["quant"]
    assert q["verdict4"] == "moderate" and q["verdict8"] == "low"


def test_gains_find_outlier_channels():
    v = 1 + RNG.normal(0, 0.02, 128).astype(np.float32)
    v[9] = 40.0
    g = I.gains(v)
    assert g["top_channels"][0]["index"] == 9 and g["outlier_count"] == 1 and g["median"] == pytest.approx(1.0, abs=0.05)


def test_compute_never_raises_on_odd_input():
    bad = np.ones((16, 16), np.float32)
    bad[2, 2] = np.nan
    assert I.compute(bad, "x.weight")["notes"] and I.compute(np.zeros((0, 4), np.float32), "x")["notes"]
    one = I.compute(np.ones(16, np.float32), "model.norm.weight")
    assert one["structure"]["type"] == "gains" and one["spectral"] is None
    generic = I.compute(RNG.normal(0, 1, (40, 24)).astype(np.float32), "model.layers.0.block_sparse_moe.gate.weight")
    assert generic["structure"]["type"] == "lines" and generic["structure"]["top_rows"]


# ---- API --------------------------------------------------------------------------------------------------------

@pytest.fixture
def served(tmp_path):
    w = RNG.normal(0, 0.02, (256, 128)).astype(np.float32)
    w[5, 7] = 2.0
    write_st(tmp_path / "m.safetensors", [("model.layers.2.mlp.down_proj.weight", w),
                                          ("model.layers.2.input_layernorm.weight", 1 + RNG.normal(0, .05, 128)),
                                          ("model.layers.2.self_attn.q_proj.weight", RNG.normal(0, .02, (64, 128)))])
    srv = make_server(tmp_path, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", tmp_path
    srv.shutdown()
    srv.server_close()


def _get(base, path):
    st, body, _ = raw(base + path)
    return st, json.loads(body)


def test_insights_endpoint_down_proj(served):
    base, _ = served
    st, d = _get(base, "/api/models/m/insights?tensor=model.layers.2.mlp.down_proj.weight")
    assert st == 200 and d["kind"] == "down" and d["structure"]["type"] == "memory"
    assert d["outliers"]["super_weight"]["row"] == 5 and d["outliers"]["super_weight"]["col"] == 7
    assert d["spectral"]["effective_rank"] > 1 and d["spectral"]["chart"]["rank"][0] == 1
    assert json.dumps(d, allow_nan=False)                              # strict JSON, no NaN


def test_insights_endpoint_norm_and_attention(served):
    base, _ = served
    st, d = _get(base, "/api/models/m/insights?tensor=model.layers.2.input_layernorm.weight")
    assert st == 200 and d["structure"]["type"] == "gains" and d["spectral"] is None
    st, d = _get(base, "/api/models/m/insights?tensor=model.layers.2.self_attn.q_proj.weight")
    assert st == 200 and d["kind"] == "q" and d["structure"]["type"] in ("lines", "heads")


def test_insights_errors(served):
    base, _ = served
    assert raw(base + "/api/models/m/insights")[0] == 400
    assert raw(base + "/api/models/m/insights?tensor=")[0] == 400
    assert raw(base + "/api/models/m/insights?tensor=nope")[0] == 404
    assert raw(base + "/api/models/zzz/insights?tensor=a")[0] == 404


def test_insights_are_cached_in_memory_and_on_disk(served, monkeypatch):
    base, tmp = served
    p = "/api/models/m/insights?tensor=model.layers.2.mlp.down_proj.weight"
    st, first = _get(base, p)
    calls = []
    real = I.compute
    monkeypatch.setattr(I, "compute", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert _get(base, p) == (200, first) and not calls                  # memory
    srv2 = make_server(tmp, 0)                                          # a new server on the same cache directory
    threading.Thread(target=srv2.serve_forever, daemon=True).start()
    try:
        assert _get(f"http://127.0.0.1:{srv2.server_address[1]}", p) == (200, first) and not calls   # disk
    finally:
        srv2.shutdown()
        srv2.server_close()


def test_big_tensors_are_skipped_not_half_computed(served, monkeypatch):
    base, _ = served
    monkeypatch.setattr(I, "MAX_NUMEL", 1000)
    st, d = _get(base, "/api/models/m/insights?tensor=model.layers.2.mlp.down_proj.weight")
    assert st == 200 and "skipped" in d and d["spectral"] is None and d["structure"] is None


def test_pages_never_wait_for_insights(served, monkeypatch):
    base, _ = served

    def boom(*a, **k):
        raise AssertionError("insights computed for a page or /inspect")
    monkeypatch.setattr(I, "compute", boom)
    assert raw(base + "/view")[0] == 200 and raw(base + "/view/m")[0] == 200
    assert raw(base + "/api/models/m/inspect?tensor=model.layers.2.mlp.down_proj.weight")[0] == 200
