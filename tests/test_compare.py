import json

import numpy as np

from tests.test_viewer import _local, get

HF = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
      "attn_o": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
      "ffn_down": "mlp.down_proj"}


def model(seed, layers=2, scale=1.0):
    r = np.random.default_rng(seed)
    t = [("model.embed_tokens.weight", r.normal(size=(16, 8)))]
    for i in range(layers):
        p = f"model.layers.{i}."
        for nm in HF.values():
            t.append((p + nm + ".weight", r.normal(size=(8, 8))))
        t.append((p + "input_layernorm.weight", r.normal(size=8)))
    t += [("model.norm.weight", r.normal(size=8)), ("lm_head.weight", r.normal(size=(16, 8)))]
    return [(n, a * scale) for n, a in t]


def _srv(tmp_path):
    return _local(tmp_path, {"my model.safetensors": model(1), "b.safetensors": model(2, scale=10.0)})


def test_compare_ok(tmp_path):
    srv, url = _srv(tmp_path)
    try:
        st, body, h = get(url + "/compare?a=my%20model&b=b")
        t_st, t_body, _ = get(url + "/api/models/my%20model/terrain")
    finally:
        srv.shutdown()
        srv.server_close()
    assert st == 200 and h["Content-Type"].startswith("text/html")
    assert body.count("<canvas") == 2 and "/static/terrain.js" in body
    assert "/api/models/my%20model/terrain" in body and "/api/models/b/terrain" in body
    assert t_st == 200 and json.loads(t_body)["layers"]


def test_compare_404(tmp_path):
    srv, url = _srv(tmp_path)
    try:
        for q in ("a=zz&b=b", "a=b&b=zz", "b=b", "a=b", "a=&b=b", "a=%3Cx%3E&b=b"):
            st, body, h = get(url + "/compare?" + q)
            assert st == 404, q
            assert h["Content-Type"].startswith("text/html") and "Unknown model" in body
            assert "<x>" not in body
        assert get(url + "/compare?a=b&b=b", "POST")[0] == 405
    finally:
        srv.shutdown()
        srv.server_close()


def _p(layers, bins, hidden, h):
    return {"layers": layers, "bins": bins, "hidden": hidden, "heights": h}


def test_terrain_diff_values():
    from model_viz.terrain import terrain_diff
    r = terrain_diff(_p([0, 3], 2, 4, [[1, 2], [3, 4]]), _p([0, 3], 2, 4, [[1.5, 2], [2, 6]]))
    assert r["comparable"] and r["diff"] == [[.5, 0], [-1, 2]]
    assert r["mean_abs"] == 0.875 and r["max_abs"] == 2
    assert r["top"][0] == {"layer": 3, "bin": 1, "channels": [2, 4], "diff": 2}
    assert [abs(t["diff"]) for t in r["top"]] == [2, 1, .5, 0]
    bad = terrain_diff(_p([0], 2, 4, [[1, 2]]), _p([0, 1], 2, 4, [[1, 2], [1, 2]]))
    assert not bad["comparable"] and "layers" in bad["reason"] and "diff" not in bad


def test_terrain_diff_endpoint_and_errors(tmp_path, monkeypatch):
    calls = []
    import model_viz.server as S
    orig = S.model_terrain
    monkeypatch.setattr(S, "model_terrain", lambda *a, **k: (calls.append(1), orig(*a, **k))[1])
    srv, url = _local(tmp_path, {"my model.safetensors": model(1), "b.safetensors": model(2, scale=10.0),
                                 "c.safetensors": model(3, layers=3)})
    try:
        ta = json.loads(get(url + "/api/models/my%20model/terrain")[1])
        tb = json.loads(get(url + "/api/models/b/terrain")[1])
        n = len(calls)
        st, body, _ = get(url + "/api/analysis/terrain-diff?a=my%20model&b=b")
        r = json.loads(body)
        assert st == 200 and r["comparable"] and len(calls) == n
        assert np.allclose(r["diff"], np.array(tb["heights"]) - np.array(ta["heights"]))
        assert len(r["top"]) == 5
        nc = json.loads(get(url + "/api/analysis/terrain-diff?a=my%20model&b=c")[1])
        assert nc["comparable"] is False and isinstance(nc["reason"], str) and "diff" not in nc
        assert get(url + "/api/analysis/terrain-diff?a=zz&b=b")[0] == 404
        assert get(url + "/api/analysis/terrain-diff?a=b&b=zz")[0] == 404
        assert get(url + "/api/analysis/terrain-diff?b=b")[0] == 400
        assert get(url + "/api/analysis/terrain-diff?a=b&b=")[0] == 400
        assert get(url + "/api/analysis/terrain-diff?a=b&b=b", "POST")[0] == 405
        page = get(url + "/compare?a=my%20model&b=b")[1]
        js = get(url + "/static/terrain.js")[1]
    finally:
        srv.shutdown()
        srv.server_close()
    assert 'id="terrain-diff"' in page and "terrain-diff?a=my%20model&amp;b=b" in page
    assert page.count("<canvas") == 2
    assert "data-diff-url" in js and "mean_abs" in js and "reason" in js
