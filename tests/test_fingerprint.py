import json
import math
import urllib.error
import urllib.request
import threading

import numpy as np
import pytest

from model_viz.fingerprint import classify, tensor_descriptors
from model_viz.server import make_server
from test_server import write_st


@pytest.mark.parametrize("a,b", [
    ("model.layers.3.self_attn.q_proj.weight", "blk.3.attn_q.weight"),
    ("model.layers.3.self_attn.o_proj.weight", "blk.3.attn_output.weight"),
    ("model.layers.3.input_layernorm.weight", "blk.3.attn_norm.weight"),
    ("model.layers.3.mlp.gate_proj.weight", "blk.3.ffn_gate.weight"),
    ("model.layers.3.mlp.up_proj.weight", "blk.3.ffn_up.weight"),
    ("model.layers.3.mlp.down_proj.weight", "blk.3.ffn_down.weight"),
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("lm_head.weight", "output.weight"),
    ("model.norm.weight", "output_norm.weight"),
])
def test_classify_pairs(a, b):
    assert classify(a) == classify(b)


def test_classify_values():
    assert classify("model.layers.12.mlp.down_proj.weight") == (12, "ffn_down")
    assert classify("blk.0.attn_norm.weight") == (0, "norm")
    assert classify("model.embed_tokens.weight") == (None, "embed")
    assert classify("output.weight") == (None, "output")
    assert classify("output_norm.weight") == (None, "norm")
    assert classify("foo.bar") == (None, "other")


def test_descriptors():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 64)).astype(np.float32)
    d, prof = tensor_descriptors((64, 64), x.reshape(-1))
    assert abs(d["rms"] - float(np.sqrt((x ** 2).mean()))) < 0.01 * d["rms"]
    assert abs(d["kurtosis"]) < 0.5
    assert len(prof) == 32
    y = x.copy()
    y[0, :8] = 100
    assert tensor_descriptors((64, 64), y.reshape(-1))[0]["outlier_fraction"] > 0
    c, _ = tensor_descriptors((4, 4), np.ones(16, np.float32))
    assert c["kurtosis"] == 0.0
    bad = np.full(16, np.nan, np.float32)
    bad[0] = np.inf
    db, pb = tensor_descriptors((4, 4), bad)
    assert all(math.isfinite(v) for v in list(db.values()) + pb)
    d1, p1 = tensor_descriptors((10,), np.arange(10, dtype=np.float32))
    assert d1["spectral_decay"] is None and len(p1) == 32
    r1 = np.outer(np.arange(1, 9), np.arange(1, 9)).astype(np.float32)
    assert tensor_descriptors((8, 8), r1.reshape(-1))[0]["spectral_decay"] > 0.99
    for shape in [(1,), (5,), (3, 4), (64, 64), (0,)]:
        n = int(np.prod(shape))
        _, p = tensor_descriptors(shape, np.ones(n, np.float32))
        assert len(p) == 32 and all(math.isfinite(v) for v in p)
    col = np.ones((8, 64), np.float32)
    col[:, 63] = 50
    _, p = tensor_descriptors((8, 64), col.reshape(-1))
    assert p[31] == max(p)


def layers(n, seed):
    rng = np.random.default_rng(seed)
    t = [("model.embed_tokens.weight", rng.normal(size=(8, 4)))]
    for i in range(n):
        t.append((f"model.layers.{i}.self_attn.q_proj.weight", rng.normal(size=(4, 4))))
        t.append((f"model.layers.{i}.input_layernorm.weight", rng.normal(size=(4,))))
    return t


def get(base, path):
    try:
        with urllib.request.urlopen(base + path) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, None


def test_endpoint(tmp_path):
    write_st(tmp_path / "a.safetensors", layers(3, 1))
    write_st(tmp_path / "b.safetensors", layers(3, 2))
    write_st(tmp_path / "c.safetensors", layers(2, 3))
    nan = layers(1, 4)
    nan[0] = (nan[0][0], np.full((8, 4), np.nan))
    write_st(tmp_path / "n.safetensors", nan + [("weird.thing", np.ones(3))])
    (tmp_path / "bad.safetensors").write_bytes(b"\x01\x02")
    srv = make_server(tmp_path, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/api/models/"
    try:
        s, a = get(base, "a/fingerprint")
        assert s == 200 and isinstance(a["version"], int)
        assert len(a["vector"]) >= 16 and all(math.isfinite(v) for v in a["vector"])
        assert [x["name"] for x in a["tensors"]] == [n for n, _ in layers(3, 1)]
        assert get(base, "a/fingerprint")[1] == a
        b = get(base, "b/fingerprint")[1]
        c = get(base, "c/fingerprint")[1]
        assert len(a["vector"]) == len(b["vector"]) == len(c["vector"]) and a["vector"] != b["vector"]
        s, n = get(base, "n/fingerprint")
        assert s == 200 and all(math.isfinite(v) for v in n["vector"])
        assert n["tensors"][-1]["layer"] is None and n["tensors"][-1]["role"] == "other"
        assert get(base, "nope/fingerprint")[0] == 404
        assert get(base, "bad/fingerprint")[0] == 422
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)
