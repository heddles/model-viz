import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from model_viz.channels import scan_channels
from model_viz.server import make_server
from tests.test_fingerprint import write_st

H = 16
HOT = 5
WOUT = 9


def build(path, experts=6, layers=2):
    r = np.random.default_rng(0)

    def w(rows, cols):
        return r.normal(size=(rows, cols))

    def hot(rows):
        a = w(rows, H)
        a[:, HOT] *= 5
        return a

    t = [("model.embed_tokens.weight", w(32, H))]
    for i in range(layers):
        p = f"model.layers.{i}."
        for nm in ("q_proj", "k_proj", "v_proj"):
            t.append((p + f"self_attn.{nm}.weight", hot(64)))
        o = w(H, 64)
        o[WOUT] *= 5
        t.append((p + "self_attn.o_proj.weight", o))
        t.append((p + "mlp.gate.weight", hot(8)))
        for e in range(experts):
            for nm in ("gate_proj", "up_proj"):
                t.append((p + f"mlp.experts.{e}.{nm}.weight", w(32, H)))
            t.append((p + f"mlp.experts.{e}.down_proj.weight", w(H, 32)))
        g = np.ones(H)
        g[HOT] = 8
        t.append((p + "input_layernorm.weight", g))
    t.append(("model.norm.weight", np.ones(H)))
    t.append(("lm_head.weight", w(32, H)))
    write_st(path, t)


@pytest.fixture
def model(tmp_path):
    build(tmp_path / "m.safetensors")
    return tmp_path / "m.safetensors"


def test_planted_channel_ranked_first(model):
    res = scan_channels(model)
    assert res["hidden_size"] == H
    top = res["channels"][0]
    assert top["channel"] == HOT
    assert top["high_in"] == 8  # q, k, v, router in two layers
    assert top["readers"] == res["tensors_scanned"]["readers"]
    assert top["norm_ratio"] == pytest.approx(8.0)
    assert top["max_ratio"] > 3 and top["median_ratio"] >= 1
    assert top["writer_high_in"] == 0
    assert len(top["examples"]) == 6
    assert all(r >= 2 for _, r in top["examples"])
    assert [r for _, r in top["examples"]] == sorted((r for _, r in top["examples"]), reverse=True)
    assert any("input_layernorm" in n for n, _ in top["examples"])
    assert [l["layer"] for l in res["by_layer"]] == [0, 1]
    assert res["by_layer"][0]["top"][0][0] == HOT
    assert res["embeddings"] == [{"tensor": "model.embed_tokens.weight", "kind": "embedding"}]


def test_writer_only_outlier(model):
    res = scan_channels(model)
    ch = {c["channel"]: c for c in res["channels"]}
    assert ch[WOUT]["writer_high_in"] == 2  # o_proj in both layers
    assert ch[WOUT]["high_in"] == 0 and ch[WOUT]["norm_ratio"] < 3


def test_expert_sampling_cap(model):
    res = scan_channels(model)
    assert res["skipped"]["experts_sampled_per_layer"] == 4
    # per layer: q, k, v, router + 4 sampled experts x (gate, up); plus lm_head
    assert res["tensors_scanned"]["readers"] == 2 * (4 + 8) + 1
    # o_proj + 4 experts' down per layer, plus the embedding
    assert res["tensors_scanned"]["writers"] == 2 * (1 + 4) + 1
    assert res["tensors_scanned"]["norms"] == 3
    assert res["skipped"]["expert_tensors_skipped"] == 2 * 2 * 3


@pytest.fixture
def srv(tmp_path):
    build(tmp_path / "m.safetensors")
    s = make_server(tmp_path, 0, cache_dir=tmp_path / "cache")
    th = threading.Thread(target=s.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{s.server_address[1]}/api/models/", s
    s.shutdown()
    s.server_close()
    th.join(5)


def get(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def model_id(base):
    return get(base[:-1])[1][0]["id"]


def test_endpoint_small_is_sync(srv):
    base, s = srv
    mid = model_id(base)
    assert get(f"{base}{mid}/channels/status")[1]["state"] == "idle"
    st, body = get(f"{base}{mid}/channels")
    assert st == 200 and body["channels"][0]["channel"] == HOT
    assert get(f"{base}{mid}/channels/status")[1] == {"state": "ready", "progress": 1.0}
    assert get(f"{base}nope/channels")[0] == 404


def test_endpoint_background_202_then_200(srv, monkeypatch):
    base, s = srv
    from model_viz import server as srvmod
    monkeypatch.setattr(srvmod, "VIEW_SYNC_ELEMENTS", 0)
    gate = threading.Event()
    real = s.channel_jobs.compute

    def slow(path, progress=None):
        gate.wait(5)
        return real(path, progress=progress)
    s.channel_jobs.compute = slow
    mid = model_id(base)
    st, body = get(f"{base}{mid}/channels")
    assert st == 202 and body["state"] == "computing" and 0 <= body["progress"] <= 1
    assert get(f"{base}{mid}/channels/status")[1]["state"] == "computing"
    gate.set()
    for _ in range(100):
        st, body = get(f"{base}{mid}/channels")
        if st == 200:
            break
        time.sleep(0.05)
    assert st == 200 and body["channels"][0]["channel"] == HOT
    # the disk cache survives a restart
    s2 = make_server(s.models_dir, 0, cache_dir=s.disk.root)
    key = next(iter(s.channel_jobs._mem))
    assert s2.channel_jobs.status(key)["state"] == "ready"
    s2.server_close()
