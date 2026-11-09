import json
import math
import struct
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from model_viz import fingerprint as fp
from model_viz.fingerprint import classify, model_fingerprint, tensor_descriptors
from model_viz.server import make_server


def write_st(path, tensors):
    header, blobs, off = {}, [], 0
    for name, arr in tensors:
        raw = np.asarray(arr, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(np.shape(arr)), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def model(seed, layers=2, scale=1.0):
    r = np.random.default_rng(seed)
    t = [("model.embed_tokens.weight", r.normal(size=(16, 8)))]
    for i in range(layers):
        p = f"model.layers.{i}."
        for nm in ("self_attn.q_proj", "self_attn.k_proj", "mlp.gate_proj", "mlp.down_proj"):
            t.append((p + nm + ".weight", r.normal(size=(8, 8))))
        t.append((p + "input_layernorm.weight", r.normal(size=8)))
    t += [("model.norm.weight", r.normal(size=8)), ("lm_head.weight", r.normal(size=(16, 8)))]
    return [(n, a * scale) for n, a in t]


@pytest.mark.parametrize("hf,gg,exp", [
    ("model.layers.12.self_attn.q_proj.weight", "blk.12.attn_q.weight", (12, "attn_q")),
    ("model.layers.3.self_attn.k_proj.weight", "blk.3.attn_k.weight", (3, "attn_k")),
    ("model.layers.3.self_attn.v_proj.weight", "blk.3.attn_v.weight", (3, "attn_v")),
    ("model.layers.3.self_attn.o_proj.weight", "blk.3.attn_output.weight", (3, "attn_o")),
    ("model.layers.0.mlp.gate_proj.weight", "blk.0.ffn_gate.weight", (0, "ffn_gate")),
    ("model.layers.0.mlp.up_proj.weight", "blk.0.ffn_up.weight", (0, "ffn_up")),
    ("model.layers.0.mlp.down_proj.weight", "blk.0.ffn_down.weight", (0, "ffn_down")),
    ("model.layers.1.input_layernorm.weight", "blk.1.attn_norm.weight", (1, "norm")),
    ("model.layers.1.post_attention_layernorm.weight", "blk.1.ffn_norm.weight", (1, "norm")),
    ("model.embed_tokens.weight", "token_embd.weight", (None, "embed")),
    ("lm_head.weight", "output.weight", (None, "output")),
    ("model.norm.weight", "output_norm.weight", (None, "norm")),
])
def test_classify_pairs(hf, gg, exp):
    assert classify(hf) == classify(gg) == exp


@pytest.mark.parametrize("name", ["rotary_emb.inv_freq", "blk.0.attn_qkv.weight",
                                  "blk.0.ffn_gate_inp.weight", ""])
def test_classify_other(name):
    assert classify(name)[1] == "other"


def kurt(a):
    a = a.astype(np.float64).ravel()
    d = a - a.mean()
    return (d ** 4).mean() / (d ** 2).mean() ** 2 - 3


def test_descriptors_match_numpy():
    r = np.random.default_rng(1)
    a = r.normal(size=(40, 24)).astype(np.float32)
    a[3, 5] = 100.0
    d, prof = tensor_descriptors(a.shape, a)
    a64 = a.astype(np.float64)
    rms = np.sqrt((a64 ** 2).mean())
    assert d["rms"] == pytest.approx(rms, rel=1e-6)
    assert d["kurtosis"] == pytest.approx(kurt(a), rel=1e-6)
    assert d["outlier_fraction"] == pytest.approx((np.abs(a64) > 6 * rms).mean())
    assert d["outlier_fraction"] > 0
    s = np.linalg.svd(a64, compute_uv=False) ** 2
    k = math.ceil(0.1 * len(s))
    assert d["spectral_decay"] == pytest.approx(s[:k].sum() / s.sum(), rel=1e-6)
    assert len(prof) == 32
    v = r.normal(size=100).astype(np.float32)
    d1, _ = tensor_descriptors(v.shape, v)
    assert d1["spectral_decay"] is None
    assert d1["kurtosis"] == pytest.approx(kurt(v), rel=1e-6)
    c = r.normal(size=(4, 3, 5)).astype(np.float32)
    d3, _ = tensor_descriptors(c.shape, c)
    s = np.linalg.svd(c.reshape(4, 15).astype(np.float64), compute_uv=False) ** 2
    assert d3["spectral_decay"] == pytest.approx(s[:1].sum() / s.sum(), rel=1e-6)


@pytest.mark.parametrize("shape", [(6, 5), (30,)])
@pytest.mark.parametrize("val", [0.0, 3.0])
def test_constant(shape, val):
    d, prof = tensor_descriptors(shape, np.full(shape, val, dtype=np.float32))
    assert d["kurtosis"] == 0.0 and d["outlier_fraction"] == 0
    assert all(math.isfinite(x) for x in prof)
    assert all(v is None or math.isfinite(v) for v in d.values())


def test_nonfinite():
    a = np.ones((4, 4), dtype=np.float32)
    a[0, 0], a[1, 1], a[2, 2] = np.nan, np.inf, -np.inf
    d, prof = tensor_descriptors(a.shape, a)
    assert all(math.isfinite(v) for v in list(d.values()) + prof)


def test_chunking_equivalence(monkeypatch):
    r = np.random.default_rng(2)
    for shape in [(30, 17), (1000,)]:
        a = r.normal(size=shape).astype(np.float32)
        ref = tensor_descriptors(shape, a)
        monkeypatch.setattr(fp, "CHUNK", 50)
        got = tensor_descriptors(shape, a)
        monkeypatch.undo()
        for k in ref[0]:
            if ref[0][k] is None:
                assert got[0][k] is None
            else:
                assert got[0][k] == pytest.approx(ref[0][k], rel=1e-9)
        assert got[1] == pytest.approx(ref[1], rel=1e-9)


class Lazy:
    def __init__(self, a):
        self.a, self.size, self.max_take = a.ravel(), a.size, 0

    def take(self, idx):
        self.max_take = max(self.max_take, len(idx))
        return self.a.take(idx)

    def __array__(self, *a, **k):
        raise AssertionError("whole tensor read")


def test_bounded_reads(monkeypatch):
    monkeypatch.setattr(fp, "CHUNK", 1000)
    a = np.random.default_rng(3).normal(size=(600, 300)).astype(np.float32)
    w = Lazy(a)
    d, _ = tensor_descriptors(a.shape, w)
    assert w.max_take <= 65536
    assert 0 <= d["spectral_decay"] <= 1
    assert tensor_descriptors(a.shape, Lazy(a))[0] == d


def test_profile_spike():
    a = np.full((8, 64), 0.01, dtype=np.float32)
    a[:, 37] = 5.0
    _, p = tensor_descriptors(a.shape, a)
    assert len(p) == 32 and int(np.argmax(p)) == 37 * 32 // 64
    v = np.full(200, 0.01, dtype=np.float32)
    v[150] = 5.0
    _, p = tensor_descriptors(v.shape, v)
    assert int(np.argmax(p)) == 150 * 32 // 200
    b = np.random.default_rng(4).normal(size=(4, 5)).astype(np.float32)
    _, p = tensor_descriptors(b.shape, b)
    cn = np.sqrt((b.astype(np.float64) ** 2).sum(0))
    assert p == pytest.approx([cn[(i * 5) // 32] for i in range(32)])
    _, p = tensor_descriptors((7,), np.arange(7, dtype=np.float32))
    assert len(p) == 32 and all(math.isfinite(x) for x in p)


def test_vector(tmp_path):
    for n, kw in (("a", dict(seed=1)), ("a10", dict(seed=1, scale=10.0)),
                  ("b", dict(seed=2)), ("c", dict(seed=1, layers=3))):
        write_st(tmp_path / f"{n}.safetensors", model(**kw))
    f = {n: model_fingerprint(tmp_path / f"{n}.safetensors") for n in ("a", "a10", "b", "c")}
    assert f["a"] == model_fingerprint(tmp_path / "a.safetensors")
    assert f["a10"]["vector"] != f["a"]["vector"]
    assert f["a10"]["vector"][0] - f["a"]["vector"][0] == pytest.approx(1.0, abs=1e-4)
    assert f["a"]["vector"] != f["b"]["vector"]
    assert len(f["a"]["vector"]) == len(f["b"]["vector"]) == len(f["c"]["vector"]) >= 16
    assert all(math.isfinite(x) for x in f["a"]["vector"])


@pytest.fixture
def base(tmp_path):
    d = tmp_path / "models"
    d.mkdir()
    t = model(5, layers=1)
    write_st(d / "m.safetensors", t[::-1])
    (d / "bad.safetensors").write_bytes(struct.pack("<Q", 1 << 60) + b"{}")
    srv = make_server(d, 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", [n for n, _ in t[::-1]]
    srv.shutdown()
    srv.server_close()
    th.join(5)


def get(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_endpoint(base):
    url, names = base
    st, body = get(url + "/api/models/m/fingerprint")
    assert st == 200

    def bad(c):
        raise ValueError(c)

    j = json.loads(body, parse_constant=bad)
    assert isinstance(j["version"], int) and len(j["vector"]) >= 16
    assert [t["name"] for t in j["tensors"]] == names
    t0 = j["tensors"][0]
    assert (t0["layer"], t0["role"]) == (None, "output")
    assert set(t0["descriptors"]) == {"rms", "kurtosis", "outlier_fraction", "spectral_decay"}
    assert len(t0["profile"]) == 32
    assert get(url + "/api/models/nope/fingerprint")[0] == 404
    assert get(url + "/api/models/bad/fingerprint")[0] == 422
