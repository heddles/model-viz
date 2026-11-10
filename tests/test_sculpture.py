import json
import math
import struct
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from model_viz.fingerprint import model_fingerprint
from model_viz.sculpture import build_sculpture
from model_viz.server import make_server

ROLES = ("attn_q", "attn_k", "attn_v", "attn_o", "ffn_gate", "ffn_up", "ffn_down", "norm")
HF = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
      "attn_o": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
      "ffn_down": "mlp.down_proj"}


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
        for nm in HF.values():
            t.append((p + nm + ".weight", r.normal(size=(8, 8))))
        t.append((p + "input_layernorm.weight", r.normal(size=8)))
    t += [("model.norm.weight", r.normal(size=8)), ("lm_head.weight", r.normal(size=(16, 8)))]
    return [(n, a * scale) for n, a in t]


def synth(layers, rms=0.05, kurt=3.0, prof=None):
    prof = prof if prof is not None else [1.0] * 32
    ent = lambda layer, role: {"name": "x", "layer": layer, "role": role,
                               "descriptors": {"rms": rms, "kurtosis": kurt}, "profile": list(prof)}
    t = [ent(None, "embed")]
    t += [ent(i, r) for i in range(layers) for r in ROLES]
    t += [ent(None, "norm"), ent(None, "output")]
    return {"tensors": t}


def mean_dist(a, b):
    assert len(a["vertices"]) == len(b["vertices"])
    return float(np.mean(np.linalg.norm(np.array(a["vertices"]) - np.array(b["vertices"]), axis=1)))


@pytest.fixture
def srv(tmp_path):
    d = tmp_path / "models"
    d.mkdir()
    write_st(d / "m.safetensors", model(5))
    write_st(d / "m10.safetensors", model(5, scale=10.0))
    write_st(d / "m1.safetensors", [(n, a * 1.01) for n, a in model(5)])
    (d / "bad.safetensors").write_bytes(struct.pack("<Q", 1 << 60) + b"{}")
    s = make_server(d, 0)
    th = threading.Thread(target=s.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{s.server_address[1]}", d
    s.shutdown()
    s.server_close()
    th.join(5)


def get(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def sc(base, mid):
    code, body = get(f"{base}/api/models/{mid}/sculpture")
    assert code == 200
    return json.loads(body)


def test_shape_and_layers(srv):
    s = sc(srv[0], "m")
    assert set(s) == {"layers", "vertices", "faces", "colors", "layer_of_vertex"}
    assert s["layers"] == 2
    assert len(s["vertices"]) == len(s["colors"]) == len(s["layer_of_vertex"])


def test_order_and_validity(srv):
    s = sc(srv[0], "m")
    lov, v = s["layer_of_vertex"], np.array(s["vertices"])
    assert -1 in lov and set(lov) == {-1, 0, 1}
    pos = [x for x in lov if x >= 0]
    assert pos == sorted(pos)
    zs = [v[[i for i, x in enumerate(lov) if x == k], 2].mean() for k in (0, 1)]
    assert zs[0] < zs[1]
    assert all(lov.count(k) >= 64 for k in (0, 1))
    assert np.isfinite(v).all()
    n = len(v)
    assert all(len(set(f)) == 3 and all(0 <= i < n for i in f) for f in s["faces"])
    assert all(len(c) == 3 and all(0 <= x <= 1 for x in c) for c in s["colors"])


def test_parts_not_a_box():
    s = build_sculpture(synth(1))
    v = np.array(s["vertices"])[np.array(s["layer_of_vertex"]) == 0]
    ang = np.arctan2(v[:, 1], v[:, 0])
    # eight separated lobes: vertices occupy all 8 angular sectors
    assert len(set(((ang + np.pi) / (2 * np.pi) * 8 + 0.5).astype(int) % 8)) == 8
    assert len(v) == 8 * 8 * 16


def test_magnitude_matters(srv):
    base = srv[0]
    a, a10, a1 = sc(base, "m"), sc(base, "m10"), sc(base, "m1")
    assert a != a10
    assert mean_dist(a, a10) > 2 * mean_dist(a, a1)


def test_color_profile_determinism():
    lo, hi = build_sculpture(synth(1, kurt=0.0)), build_sculpture(synth(1, kurt=40.0))
    assert lo["colors"] != hi["colors"] and lo["vertices"] == hi["vertices"]
    prof = [1.0] * 31 + [20.0]
    p = build_sculpture(synth(1, prof=prof))
    flat = build_sculpture(synth(1))
    assert p["colors"] == flat["colors"] and p["vertices"] != flat["vertices"]
    assert json.dumps(build_sculpture(synth(2))) == json.dumps(build_sculpture(synth(2)))


def test_size_caps():
    s = build_sculpture(synth(70))
    assert s["layers"] == 70
    assert len(s["vertices"]) <= 200_000 and len(s["faces"]) <= 400_000
    assert len(build_sculpture(synth(70, rms=2.0, kurt=9.0))["vertices"]) == len(s["vertices"])
    with pytest.raises(ValueError):
        build_sculpture(synth(1000))


def test_errors_and_equivalence(srv):
    base, d = srv
    assert get(f"{base}/api/models/nope/sculpture")[0] == 404
    assert get(f"{base}/api/models/bad/sculpture")[0] == 422
    assert get(f"{base}/api/models/m/sculpture")[0] == 200
    fp = model_fingerprint(d / "m.safetensors")
    assert build_sculpture(fp) == sc(base, "m")
    # GGUF-named entries classify to the same layers
    gg = json.loads(json.dumps(fp))
    for e in gg["tensors"]:
        e["name"] = "blk." + e["name"]
    assert build_sculpture(gg)["layers"] == build_sculpture(fp)["layers"] == 2
