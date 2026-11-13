import json
import struct
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from model_viz import server as srvmod
from model_viz import terrain as T
from model_viz.fingerprint import classify
from model_viz.readers import read_values
from model_viz.server import make_server
from tests.test_distances import Q8_0, F32, q8
from tests.test_fingerprint import write_st
from tests.test_readers import build_gguf


@pytest.fixture
def srv(tmp_path):
    s = make_server(tmp_path, 0)
    th = threading.Thread(target=s.serve_forever, daemon=True)
    th.start()
    yield tmp_path, f"http://127.0.0.1:{s.server_address[1]}/api/models/", s
    s.shutdown()
    s.server_close()
    th.join(5)


def get(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def oracle(named, hidden):
    """named: (name, ndarray) in PyTorch order -> {layer: heights}."""
    bins = min(64, hidden)
    S, N = {}, {}
    for name, a in named:
        layer, role = classify(name)
        a = np.asarray(a, dtype=np.float32).astype(np.float64)
        if layer is None or a.ndim < 2 or hidden not in a.shape:
            continue
        if role in ("attn_o", "ffn_down"):
            ax = 0
            if a.shape[0] != hidden:
                continue
        else:
            ax = a.ndim - 1 if a.shape[-1] == hidden else list(a.shape).index(hidden)
        S.setdefault(layer, np.zeros(hidden))
        N[layer] = N.get(layer, 0) + a.size // hidden
        for c in range(hidden):
            S[layer][c] += (np.take(a, c, axis=ax) ** 2).sum()
    out = {}
    for L in sorted(S):
        row = []
        for b in range(bins):
            lo, hi = b * hidden // bins, (b + 1) * hidden // bins
            row.append(np.log10(max(np.sqrt(S[L][lo:hi].sum() / (N[L] * (hi - lo))), 1e-12)))
        out[L] = row
    return out


def hf(seed=0, hidden=8, scale=1.0, layers=2):
    r = np.random.default_rng(seed)
    t = [("model.embed_tokens.weight", r.normal(size=(20, hidden)))]
    for i in range(layers):
        p = f"model.layers.{i}."
        t += [(p + "self_attn.q_proj.weight", r.normal(size=(hidden, hidden))),
              (p + "mlp.gate_proj.weight", r.normal(size=(2 * hidden, hidden))),
              (p + "mlp.down_proj.weight", r.normal(size=(hidden, 2 * hidden))),
              (p + "self_attn.o_proj.weight", r.normal(size=(hidden, hidden))),
              (p + "input_layernorm.weight", r.normal(size=hidden))]
    return [(n, a * scale) for n, a in t]


def check(body, named, hidden):
    exp = oracle(named, hidden)
    assert body["hidden"] == hidden and body["bins"] == min(64, hidden)
    assert body["layers"] == sorted(exp)
    np.testing.assert_allclose(body["heights"], [exp[L] for L in body["layers"]], atol=1e-9)


def test_hf_and_http(srv):
    d, base, _ = srv
    t = hf()
    write_st(d / "m.safetensors", t)
    st, body = get(base + "m/terrain")
    assert st == 200 and set(body) == {"version", "hidden", "bins", "layers", "heights", "norms", "summary"}
    assert body["version"] == T.TERRAIN_VERSION
    assert set(body["summary"]) == {"median", "roughness", "depth_trend", "ridges", "steps", "norm_ridges"}
    assert body["summary"] == T.terrain_summary(body["heights"], body["layers"], body["hidden"], norms=body["norms"])
    assert body["layers"] == [0, 1]
    check(body, t, 8)


def test_no_embed_modal_dim_and_many_bins(tmp_path):
    t = [("model.layers.0.self_attn.q_proj.weight", np.random.default_rng(1).normal(size=(100, 100)))]
    write_st(tmp_path / "a.safetensors", t)
    body = T.model_terrain(tmp_path / "a.safetensors")
    check(body, t, 100)
    assert body["bins"] == 64
    e = T.bin_edges(100, 64)
    assert e[0] == 0 and e[-1] == 100 and list(e) == [b * 100 // 64 for b in range(65)]
    t2 = [("model.layers.0.mlp.gate_proj.weight", np.ones((12, 8))),
          ("model.layers.0.mlp.up_proj.weight", np.ones((12, 8)))]
    write_st(tmp_path / "b.safetensors", t2)
    assert T.terrain_hidden([("x", (12, 8)), ("y", (12, 8)), ("z", (5, 3))]) == 12


def test_square_attn_o_axis0(tmp_path):
    r = np.random.default_rng(3)
    t = [("model.embed_tokens.weight", r.normal(size=(6, 8))),
         ("model.layers.0.self_attn.o_proj.weight", r.normal(size=(8, 8)) * np.arange(1, 9)[None, :])]
    write_st(tmp_path / "m.safetensors", t)
    body = T.model_terrain(tmp_path / "m.safetensors")
    check(body, t, 8)
    alt = [("model.layers.0.self_attn.o_proj.weight", t[1][1].T)]
    assert not np.allclose(oracle(alt, 8)[0], body["heights"][0])


def test_attn_o_skipped(tmp_path):
    r = np.random.default_rng(4)
    t = [("model.embed_tokens.weight", r.normal(size=(6, 8))),
         ("model.layers.0.self_attn.o_proj.weight", r.normal(size=(4, 8))),
         ("model.layers.1.self_attn.q_proj.weight", r.normal(size=(8, 8)))]
    write_st(tmp_path / "m.safetensors", t)
    body = T.model_terrain(tmp_path / "m.safetensors")
    assert body["layers"] == [1]
    check(body, t, 8)


def test_gguf_q8(tmp_path):
    r = np.random.default_rng(5)
    ws = {"token_embd.weight": r.normal(size=(16, 32)),
          "blk.0.attn_q.weight": r.normal(size=(32, 32)),
          "blk.0.ffn_down.weight": r.normal(size=(32, 64)).T[:32].T if False else r.normal(size=(32, 64)),
          "blk.1.ffn_up.weight": r.normal(size=(64, 32))}
    ts = [(n, list(a.shape[::-1]), Q8_0, q8(a)) for n, a in ws.items()]
    ts.append(("blk.0.attn_norm.weight", [32], F32, np.ones(32, "<f4")))
    p = tmp_path / "m.gguf"
    p.write_bytes(build_gguf(ts))
    deq = [(n, np.asarray(v, dtype=np.float64).reshape(s)) for n, s, v in read_values(p)]
    body = T.model_terrain(p)
    check(body, deq, 32)
    assert body["layers"] == [0, 1]


def test_scale_and_zero(tmp_path):
    write_st(tmp_path / "a.safetensors", hf())
    write_st(tmp_path / "b.safetensors", hf(scale=10))
    h1 = np.array(T.model_terrain(tmp_path / "a.safetensors")["heights"])
    h10 = np.array(T.model_terrain(tmp_path / "b.safetensors")["heights"])
    np.testing.assert_allclose(h10 - h1, 1.0, atol=1e-9)
    s1 = T.model_terrain(tmp_path / "a.safetensors")["summary"]
    s10 = T.model_terrain(tmp_path / "b.safetensors")["summary"]
    assert s10["median"] - s1["median"] == pytest.approx(1.0, abs=1e-9)
    assert s10["roughness"] == pytest.approx(s1["roughness"], abs=1e-6)
    write_st(tmp_path / "z.safetensors", hf(scale=0))
    assert np.all(np.array(T.model_terrain(tmp_path / "z.safetensors")["heights"]) == -12.0)


def test_chunking_and_bounded(tmp_path, monkeypatch):
    r = np.random.default_rng(6)
    t = hf() + [("model.layers.0.weird.a.weight", r.normal(size=(8, 3, 4))),
                ("model.layers.1.weird.b.weight", r.normal(size=(3, 8, 4)))]
    p = tmp_path / "m.safetensors"
    write_st(p, t)
    assert T.model_terrain(p, chunk=7) == T.model_terrain(p)
    sizes = []
    orig = T._read
    monkeypatch.setattr(T, "_read", lambda v, lo, hi: (sizes.append(hi - lo), orig(v, lo, hi))[1])
    T.model_terrain(p, chunk=40)
    assert max(sizes) <= 40 and len(sizes) > 1


def test_cache(srv, monkeypatch):
    d, base, _ = srv
    p = d / "m.safetensors"
    write_st(p, hf())
    calls = []
    orig = srvmod.model_terrain
    monkeypatch.setattr(srvmod, "model_terrain", lambda x, progress=None: (calls.append(1), orig(x, progress=progress))[1])
    get(base + "m/terrain")
    get(base + "m/terrain")
    assert len(calls) == 1
    write_st(p, hf(hidden=8, layers=3))
    st, body = get(base + "m/terrain")
    assert len(calls) == 2 and body["layers"] == [0, 1, 2]


def test_errors(srv):
    d, base, _ = srv
    assert get(base + "nope/terrain")[0] == 404
    (d / "bad.safetensors").write_bytes(struct.pack("<Q", 1 << 60) + b"{}")
    st, body = get(base + "bad/terrain")
    assert st == 422 and body
    write_st(d / "flat.safetensors", [("model.layers.0.norm.weight", np.ones(4))])
    st, body = get(base + "flat/terrain")
    assert st == 200 and body["hidden"] == 0 and body["layers"] == [] and body["heights"] == []


def test_per_layer_embed_ignored(tmp_path):
    r = np.random.default_rng(7)
    t = [("per_layer_token_embd.weight", r.normal(size=(6, 5))),
         ("token_embd.weight", r.normal(size=(6, 8))),
         ("blk.0.attn_q.weight", r.normal(size=(8, 8))),
         ("blk.0.ffn_up.weight", r.normal(size=(16, 8)))]
    assert T.terrain_hidden([(n, a.shape) for n, a in t]) == 8
    assert T.terrain_hidden([("per_layer_token_embd.weight", (6, 5)), ("a", (9, 3)), ("b", (9, 3))]) == 9
    write_st(tmp_path / "m.safetensors", t)
    body = T.model_terrain(tmp_path / "m.safetensors")
    assert body["hidden"] == 8
    assert body["layers"] and body["heights"]
    assert np.isfinite(np.array(body["heights"])).all()


def test_note_no_layers(tmp_path):
    p = tmp_path / "m.safetensors"
    write_st(p, [("w", np.ones((4, 4), dtype=np.float32))])
    d = T.model_terrain(p)
    assert d["layers"] == [] and d["heights"] == []
    assert isinstance(d["note"], str) and "no layers could be derived" in d["note"]


def test_note_no_hidden(tmp_path):
    p = tmp_path / "m.safetensors"
    write_st(p, [("w", np.ones((4,), dtype=np.float32))])
    d = T.model_terrain(p)
    assert d["hidden"] == 0 and d["note"]


def test_note_via_api(srv):
    tmp, base, _ = srv
    write_st(tmp / "m.safetensors", [("w", np.ones((4, 4), dtype=np.float32))])
    for _ in range(2):
        st, d = get(base + "m/terrain")
        assert st == 200 and d["layers"] == [] and d["note"]


def test_no_note_with_layers(tmp_path):
    p = tmp_path / "m.safetensors"
    write_st(p, [("blk.0.attn_q.weight", np.ones((4, 4), dtype=np.float32)),
                 ("token_embd.weight", np.ones((8, 4), dtype=np.float32))])
    d = T.model_terrain(p)
    assert d["layers"] == [0] and d.get("note") == T.NOTE_FLAT  # constant ones: flat, not "no layers"


def test_flat_note(srv, tmp_path):
    for name, scale in (("z", 0), ("c", 1)):
        t = hf(scale=0)
        if scale:
            t = [(n, np.full(v.shape, 0.5)) for n, v in t]
        write_st(tmp_path / f"{name}.safetensors", t)
        out = T.model_terrain(tmp_path / f"{name}.safetensors")
        assert out["note"] == T.NOTE_FLAT and "constant" in out["note"]
    d, base, _ = srv
    write_st(d / "f.safetensors", hf(scale=0))
    st, body = get(base + "f/terrain")
    assert st == 200 and body["note"] == T.NOTE_FLAT


def test_varying_has_no_note(tmp_path):
    write_st(tmp_path / "a.safetensors", hf())
    assert "note" not in T.model_terrain(tmp_path / "a.safetensors")


def test_no_flat_note_single_cell(tmp_path):
    p = tmp_path / "s.safetensors"
    write_st(p, hf(layers=1, hidden=1))
    d = T.model_terrain(p)
    assert d["bins"] == 1 and len(d["layers"]) == 1 and "note" not in d


def test_flat_note_mentions_nonfinite(tmp_path):
    p = tmp_path / "n.safetensors"
    write_st(p, hf(scale=np.nan))
    assert "non-finite" in T.model_terrain(p)["note"]


def S(rows, hidden=64, layers=None):
    return T.terrain_summary(rows, layers or list(range(len(rows))), hidden)


def test_summary_basics():
    s = S([[0, 1, 2], [1, 2, 3]])
    assert s["median"] == 1.5 and s["depth_trend"] == pytest.approx(1.0)
    assert s["roughness"] == pytest.approx(np.sqrt(2 / 3))
    one = S([[0, 1, 2]])
    assert one["depth_trend"] == 0.0 and one["steps"] == []
    assert S([[0, 0], [1, 1], [2, 2]], layers=[0, 2, 5])["depth_trend"] == pytest.approx(2.0)


def test_summary_ridges():
    row = [0.0] * 10
    row[1] = row[2] = 0.3
    row[7] = 0.5
    r = S([row] * 3, hidden=100)["ridges"]
    assert [x["bins"] for x in r] == [[7, 7], [1, 2]]
    assert r[0]["channels"] == [70, 80] and r[1]["channels"] == [10, 30]
    assert r[0]["height"] == pytest.approx(0.5)
    assert S([[0.15, 0, 0]] * 3)["ridges"][0]["bins"] == [0, 0]
    assert S([[0.1499, 0, 0]] * 3)["ridges"] == []
    big = [0.0] * 21
    for k, i in enumerate(range(0, 21, 3)):
        big[i] = 0.2 + 0.1 * k
    r = S([big] * 3)["ridges"]
    assert len(r) == 5 and [x["height"] for x in r] == sorted((x["height"] for x in r), reverse=True)
    assert r[-1]["height"] == pytest.approx(0.4)
    rows = [[0.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert S(rows)["ridges"] == []
    rows[1][1] = 0.5
    assert len(S(rows)["ridges"]) == 1


def rows_from_m(ms):
    return [[v, v] for v in ms]


def test_summary_steps():
    assert S(rows_from_m([0, 0.09, 0.18]))["steps"] == []
    s = S(rows_from_m([0, 0.03, 0.06, 0.16]), layers=[0, 2, 5, 9])["steps"]
    assert len(s) == 1 and s[0]["after_layer"] == 5 and s[0]["before_layer"] == 9
    assert s[0]["jump"] == pytest.approx(0.1)
    assert S(rows_from_m([0, 0.04, 0.08, 0.18]))["steps"] == []
    s = S(rows_from_m([0, 1, 1, 1, 1.5, 1.5, 2.5, 2.5, 2.5, 0.5]))["steps"]
    assert [x["jump"] for x in s] == [-2, 1, 1]
    assert len(s) == 3 and abs(s[0]["jump"]) >= abs(s[1]["jump"]) >= abs(s[2]["jump"])
    s = S(rows_from_m([0, 0, 0, -0.5, -0.5]))["steps"]
    assert s[0]["jump"] == pytest.approx(-0.5)


def test_summary_shift_and_degenerate(tmp_path):
    a = np.random.default_rng(0).normal(size=(3, 6))
    x, y = S(a.tolist()), S((a + 1).tolist())
    assert y["median"] == pytest.approx(x["median"] + 1)
    assert x["roughness"] == pytest.approx(y["roughness"])
    n = S([[float("nan"), 1.0]])
    assert n == {"median": 0.0, "roughness": 0.0, "depth_trend": 0.0, "ridges": [], "steps": [],
                 "norm_ridges": []}
    json.dumps(n, allow_nan=False)
    flat = S([[1.0, 1.0]] * 2)
    assert flat["roughness"] == 0.0 and flat["ridges"] == [] and flat["steps"] == []
    write_st(tmp_path / "n.safetensors", [("foo.weight", np.ones((4, 4)))])
    assert "summary" not in T.model_terrain(tmp_path / "n.safetensors")
    assert T.TERRAIN_VERSION == 4


# ---- norms (G28) ----

def _gain_oracle(arrs, hidden):
    bins = min(64, hidden)
    s = sum(np.asarray(a, np.float32).astype(np.float64) ** 2 for a in arrs)
    return [float(np.log10(max(np.sqrt(s[b * hidden // bins:(b + 1) * hidden // bins].sum()
                                      / (len(arrs) * ((b + 1) * hidden // bins - b * hidden // bins))), 1e-12)))
            for b in range(bins)]


def _norm_model(hidden=8, extra=()):
    r = np.random.default_rng(3)
    g1, g2 = r.normal(size=hidden), r.normal(size=hidden)
    t = [("model.embed_tokens.weight", r.normal(size=(6, hidden))),
         ("model.layers.0.self_attn.q_proj.weight", r.normal(size=(hidden, hidden))),
         ("model.layers.0.input_layernorm.weight", g1),
         ("model.layers.0.post_attention_layernorm.weight", g2),
         ("model.layers.1.self_attn.q_proj.weight", r.normal(size=(hidden, hidden)))]
    return t + list(extra), (g1, g2)


def test_norms_values_and_chunked(tmp_path):
    t, (g1, g2) = _norm_model()
    write_st(tmp_path / "a.safetensors", t)
    for chunk in (None, 3):
        b = T.model_terrain(tmp_path / "a.safetensors", chunk=chunk)
        assert len(b["norms"]) == len(b["layers"]) == 2
        np.testing.assert_allclose(b["norms"][0], _gain_oracle([g1, g2], 8), atol=1e-6)
        assert b["norms"][1] is None


def test_norms_exclusions(tmp_path):
    r = np.random.default_rng(4)
    extra = [("model.layers.0.self_attn.q_norm.weight", r.normal(size=8)),
             ("model.layers.0.self_attn.k_norm.weight", r.normal(size=8)),
             ("model.layers.0.post_feedforward_layernorm.bias", r.normal(size=8)),
             ("model.layers.0.other_norm.weight", r.normal(size=4))]
    t, (g1, g2) = _norm_model(extra=extra)
    write_st(tmp_path / "a.safetensors", t)
    b = T.model_terrain(tmp_path / "a.safetensors")
    np.testing.assert_allclose(b["norms"][0], _gain_oracle([g1, g2], 8), atol=1e-6)
    t = [x for x in t if "layernorm" not in x[0]] + extra[:2]
    write_st(tmp_path / "b.safetensors", t)
    assert T.model_terrain(tmp_path / "b.safetensors")["norms"] == [None, None]
    assert not T._is_gain("blk.0.attn_q_norm.weight", (8,), 8)
    assert T._is_gain("blk.0.attn_norm.weight", (8,), 8)


def test_norms_gguf(tmp_path):
    r = np.random.default_rng(5)
    g = r.normal(size=32).astype("<f4")
    ts = [("token_embd.weight", [32, 16], F32, r.normal(size=(16, 32)).astype("<f4")),
          ("blk.0.attn_q.weight", [32, 32], F32, r.normal(size=(32, 32)).astype("<f4")),
          ("blk.0.attn_norm.weight", [32], F32, g),
          ("blk.0.attn_q_norm.weight", [32], F32, np.ones(32, "<f4"))]
    p = tmp_path / "m.gguf"
    p.write_bytes(build_gguf(ts))
    b = T.model_terrain(p)
    np.testing.assert_allclose(b["norms"][0], _gain_oracle([g], 32), atol=1e-6)


def test_norms_single_data_pass(tmp_path, monkeypatch):
    t, _ = _norm_model()
    write_st(tmp_path / "a.safetensors", t)
    calls = []
    orig = T.read_values
    monkeypatch.setattr(T, "read_values", lambda *a, **k: (calls.append(1), orig(*a, **k))[1])
    T.model_terrain(tmp_path / "a.safetensors")
    assert len(calls) == 2


def test_degenerate_norms(tmp_path):
    from model_viz.guide import guide_example
    write_st(tmp_path / "n.safetensors", [("foo.weight", np.ones((4, 4)))])
    assert T.model_terrain(tmp_path / "n.safetensors")["norms"] == []
    write_st(tmp_path / "o.safetensors", [("model.embed_tokens.weight", np.ones((3, 4)))])
    assert T.model_terrain(tmp_path / "o.safetensors")["norms"] == []
    g = guide_example("ridge")
    assert len(g["norms"]) == len(g["layers"])


def test_norm_ridges():
    h = [[0.0] * 8] * 3
    s = T.terrain_summary(h, [0, 1, 2], 16,
                          norms=[[0, 0, 0.5, 0.5, 0, 0, 0, 0], None, [0, 0, 0.6, 0.5, 0, 0, 0, 0]])
    assert s["ridges"] == []
    assert [(r["bins"], r["channels"]) for r in s["norm_ridges"]] == [([2, 3], [4, 8])]
    assert s["norm_ridges"][0]["height"] == pytest.approx(0.55)
    assert T.terrain_summary(h, [0, 1, 2], 16, norms=[None] * 3)["norm_ridges"] == []
    assert T.terrain_summary(h, [0, 1, 2], 16)["norm_ridges"] == []


def test_findings_norm_overlap():
    from model_viz.viewer import render_findings
    def f(nch):
        return render_findings({"summary": {"median": 0, "roughness": 0, "depth_trend": 0,
                                            "ridges": [{"channels": [8, 20], "height": 1}],
                                            "norm_ridges": [{"channels": nch, "height": 0.9}], "steps": []}})
    assert "same channels as the weight ridge at channels 8 to 20" in f([16, 24])
    assert "Norm ridge: channels 30 to 40" in f([30, 40]) and "same channels as the weight ridge" not in f([30, 40])
    assert "same channels as the weight ridge" not in f([20, 24])


def test_cache_norms_and_version(srv):
    d, base, _ = srv
    write_st(d / "m.safetensors", hf())
    assert len(get(base + "m/terrain")[1]["norms"]) == 2
    from model_viz.diskcache import DiskCache, PAYLOAD_VERSIONS
    from model_viz.sharded import path_signature
    c = DiskCache(d / "c")
    key = (str(d.resolve()), path_signature(d / "m.safetensors"))
    c.put("terrain", key, {"x": 1})
    assert c.get("terrain", key) == {"x": 1}
    PAYLOAD_VERSIONS["terrain"] -= 1
    try:
        assert c.get("terrain", key) is None
    finally:
        PAYLOAD_VERSIONS["terrain"] += 1


def ridge_model(hidden=8, layers=3, ch=3):
    named = hf(hidden=hidden, layers=layers)
    out = []
    for n, a in named:
        if "down_proj" in n:
            a = a.copy()
            a[ch, :] *= 1000.0  # ffn_down hidden axis is 0
        out.append((n, a))
    return out


def brute(named, hidden, lo, hi):
    roles, layers = {}, {}
    for n, a in named:
        L, role = classify(n)
        if L is None or a.ndim < 2 or hidden not in a.shape:
            continue
        ax = 0 if role in ("attn_o", "ffn_down") else a.ndim - 1
        if a.shape[ax] != hidden:
            continue
        sq = np.moveaxis(a.astype(np.float32).astype(float) ** 2, ax, 0).reshape(hidden, -1).sum(1)[lo:hi].sum()
        roles[role] = roles.get(role, 0) + sq
        layers[L] = layers.get(L, 0) + sq
    return roles, layers


def test_ridge_roles_layers_cells(tmp_path):
    named = ridge_model()
    p = tmp_path / "m.safetensors"
    write_st(p, named)
    t = T.model_terrain(p)
    assert T.TERRAIN_VERSION == 4
    r = t["summary"]["ridges"][0]
    lo, hi = r["channels"]
    roles, layers = brute(named, 8, lo, hi)
    tot = sum(roles.values())
    assert set(r["roles"]) == {k for k, v in roles.items() if v > 0}
    assert sum(r["roles"].values()) == pytest.approx(1)
    for k, v in roles.items():
        assert r["roles"][k] == pytest.approx(v / tot, rel=1e-4)
    assert r["roles"]["ffn_down"] > 0.8
    exp = sorted(layers, key=lambda L: (-layers[L], L))[:3]
    assert r["layers"] == exp and len(r["layers"]) <= 3
    cells = t.pop("_cells")
    d = T.cell_detail(cells, t, 0, 3)
    assert d["channels"] == [3, 4] and d["tensors"][0]["role"] == "ffn_down"
    assert sum(x["share"] for x in d["tensors"]) == pytest.approx(1)
    assert [x["share"] for x in d["tensors"]] == sorted((x["share"] for x in d["tensors"]), reverse=True)
    assert T.cell_detail(cells, t, 99, 0) is None
    assert T.cell_detail(cells, t, 0, 8) is None and T.cell_detail(cells, t, 0, -1) is None


def test_cell_detail_zero_total():
    t = {"layers": [0], "bins": 2, "hidden": 4, "heights": [[0.0, 0.0]]}
    c = {"rows": {"0": [{"name": "a", "role": "attn_q", "bins": [0, 0]}, {"name": "b", "role": "ffn_up", "bins": [0, 0]}]}}
    d = T.cell_detail(c, t, 0, 1)
    assert [x["share"] for x in d["tensors"]] == [0.5, 0.5]


def _one_layer_name():
    return "model.layers.0.mlp.down_proj.weight"


@pytest.mark.parametrize("shape,hidden", [((64, 64), 64), ((64, 128), 64)])
def test_one_layer_plain(tmp_path, shape, hidden):
    p = tmp_path / "m.safetensors"
    write_st(p, [(_one_layer_name(), np.random.default_rng(0).normal(size=shape))])
    d = T.model_terrain(p)
    assert d["hidden"] == hidden and d["layers"] == [0]
    assert len(d["heights"]) == 1 and len(d["heights"][0]) == 64
    assert "no layers could be derived" not in d.get("note", "")


def test_one_layer_64_mxfp8(tmp_path):
    from tests.test_mxfp8 import write
    p = tmp_path / "m.safetensors"
    codes = np.random.default_rng(0).integers(0x20, 0x50, 64 * 64, dtype=np.uint8).tobytes()
    write(p, [(_one_layer_name(), "F8_E4M3", (64, 64), codes),
              (_one_layer_name() + "_scale", "U8", (64, 2), bytes([127]) * 128)])
    d = T.model_terrain(p)
    assert d["hidden"] == 64 and d["layers"] == [0]
    assert len(d["heights"]) == 1 and len(d["heights"][0]) == 64
    assert "no layers could be derived" not in d.get("note", "")


def test_note_no_cells(tmp_path):
    p = tmp_path / "m.safetensors"
    write_st(p, [("model.embed_tokens.weight", np.ones((10, 8))),
                 (_one_layer_name(), np.ones((4, 4)))])
    d = T.model_terrain(p)
    assert d["layers"] == [] and d["heights"] == []
    assert d["note"] == T.NOTE_NO_CELLS.format(hidden=8)
    assert "no layers could be derived" not in d["note"]
