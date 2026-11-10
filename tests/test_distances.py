import math
import struct
import threading

import numpy as np
import pytest

from model_viz.fingerprint import fingerprint_distance, model_fingerprint, tensor_distance
from model_viz.server import make_server
from tests.test_fingerprint import write_st
from tests.test_readers import build_gguf
from tests.test_server import req

F32, Q8_0 = 0, 8


def model(seed, layers=2, scale=1.0):
    """HF-named model with 32-wide matrices (Q8_0 needs last dim % 32 == 0)."""
    r = np.random.default_rng(seed)
    t = [("model.embed_tokens.weight", r.normal(size=(16, 32)))]
    for i in range(layers):
        p = f"model.layers.{i}."
        for nm in ("self_attn.q_proj", "self_attn.k_proj", "mlp.gate_proj", "mlp.down_proj"):
            t.append((p + nm + ".weight", r.normal(size=(32, 32))))
        t.append((p + "input_layernorm.weight", r.normal(size=32)))
    t += [("model.norm.weight", r.normal(size=32)), ("lm_head.weight", r.normal(size=(16, 32)))]
    return [(n, a * scale) for n, a in t]


GG = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "mlp.gate_proj": "ffn_gate",
      "mlp.down_proj": "ffn_down", "input_layernorm": "attn_norm"}


def gguf_name(n):
    if n == "model.embed_tokens.weight":
        return "token_embd.weight"
    if n == "lm_head.weight":
        return "output.weight"
    if n == "model.norm.weight":
        return "output_norm.weight"
    i = n.split(".")[2]
    for hf, g in GG.items():
        if hf in n:
            return f"blk.{i}.{g}.weight"
    raise AssertionError(n)


def q8(a):
    blocks = np.asarray(a, dtype=np.float32).reshape(-1, 32)
    out = b""
    for blk in blocks:
        d = np.float16(max(np.abs(blk).max(), 1e-12) / 127)
        qs = np.round(blk / np.float32(d)).clip(-127, 127).astype(np.int8)
        out += d.tobytes() + qs.tobytes()
    return np.frombuffer(out, dtype=np.uint8)


def write_q8_gguf(path, tensors):
    ts = []
    for n, a in tensors:
        a = np.asarray(a, dtype=np.float32)
        if a.ndim >= 2:
            ts.append((gguf_name(n), list(a.shape[::-1]), Q8_0, q8(a)))
        else:
            ts.append((gguf_name(n), list(a.shape), F32, a.astype("<f4")))
    path.write_bytes(build_gguf(ts))


@pytest.fixture
def srv(tmp_path):
    s = make_server(tmp_path, 0)
    th = threading.Thread(target=s.serve_forever, daemon=True)
    th.start()
    yield tmp_path, f"http://127.0.0.1:{s.server_address[1]}/api/analysis/distances"
    s.shutdown()
    s.server_close()
    th.join(5)


def dist(url):
    st, body, _ = req(url)
    assert st == 200
    ix = {m: i for i, m in enumerate(body["models"])}
    return lambda a, b: body["matrix"][ix[a]][ix[b]]


def test_distances_shape(srv):
    d, url = srv
    for i in range(3):
        write_st(d / f"m{i}.safetensors", model(i))
    st, body, _ = req(url)
    assert st == 200 and body["skipped"] == []
    assert body["models"] == ["m0", "m1", "m2"]
    m = np.array(body["matrix"])
    assert m.shape == (3, 3) and np.isfinite(m).all() and (m >= 0).all()
    assert (m == m.T).all() and (np.diag(m) == 0).all()
    assert m[0, 1] > 0


def test_q8_nearer_and_scale(srv):
    d, url = srv
    write_st(d / "orig.safetensors", model(1))
    write_q8_gguf(d / "orig_q8.gguf", model(1))
    write_st(d / "other.safetensors", model(2))
    write_st(d / "x10.safetensors", model(1, scale=10))
    write_st(d / "x2.safetensors", model(1, scale=2))
    f = dist(url)
    ab, q = f("orig", "other"), f("orig", "orig_q8")
    assert q < ab and q < 0.25 * ab
    assert f("orig", "x10") > 2 * q
    assert f("orig", "x2") > 0.1


def test_broken(srv):
    d, url = srv
    write_st(d / "ok1.safetensors", model(1))
    write_st(d / "ok2.safetensors", model(2))
    raw = (d / "ok1.safetensors").read_bytes()
    (d / "trunc.safetensors").write_bytes(raw[: len(raw) // 2])
    (d / "garbage.safetensors").write_bytes(b"\x00garbage" * 50)
    (d / "garbage2.gguf").write_bytes(b"GGUF" + b"\xff" * 40)
    (d / "trunc2.gguf").write_bytes(build_gguf([("a", [32], F32, np.zeros(32, "<f4"))])[:40])
    st, body, _ = req(url)
    assert st == 200
    assert body["models"] == ["ok1", "ok2"] and len(body["matrix"]) == 2
    assert {s["id"] for s in body["skipped"]} == {"trunc", "garbage", "garbage2", "trunc2"}
    assert all(isinstance(s["error"], str) and s["error"] for s in body["skipped"])


def test_empty_and_single(srv):
    d, url = srv
    assert req(url)[:2] == (200, {"models": [], "matrix": [], "skipped": []})
    write_st(d / "a.safetensors", model(1))
    assert req(url)[:2] == (200, {"models": ["a"], "matrix": [[0.0]], "skipped": []})


def test_units():
    fa, fb = model_fingerprint_of(1), model_fingerprint_of(2)
    assert fingerprint_distance(fa, fa) == 0
    assert tensor_distance(fa["tensors"][0], fa["tensors"][0]) == 0
    assert fingerprint_distance(fa, fb) == fingerprint_distance(fb, fa) > 0
    short = {"tensors": fa["tensors"][:-1]}
    assert fingerprint_distance(fa, short) == pytest.approx(1 / len(fa["tensors"]))
    assert fingerprint_distance({"tensors": []}, fa) == 1.0
    assert fingerprint_distance({"tensors": []}, {"tensors": []}) == 0.0


def model_fingerprint_of(seed, tmp=[None]):
    import tempfile, pathlib
    p = pathlib.Path(tempfile.mkdtemp()) / "m.safetensors"
    write_st(p, model(seed))
    return model_fingerprint(p)


def test_tie_order_is_deterministic():
    import copy

    from model_viz.fingerprint import _groups

    def t(name, prof):
        return {"name": name, "layer": 0, "role": "q",
                "descriptors": {"rms": 1.0, "kurtosis": 0.0, "profile": prof}}

    x, y = t("a", [1.0]), t("b", [2.0])
    g1 = _groups({"tensors": [x, y]})
    g2 = _groups({"tensors": [copy.deepcopy(y), copy.deepcopy(x)]})
    assert [e["name"] for e in g1[(0, "q")]] == [e["name"] for e in g2[(0, "q")]] == ["a", "b"]
