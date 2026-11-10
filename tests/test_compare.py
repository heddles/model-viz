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
