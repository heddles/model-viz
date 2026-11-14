import base64
import json
import struct
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from model_viz.tensor_inspect import inspect_tensor
from model_viz.server import make_server


def f32(b64):
    return np.frombuffer(base64.b64decode(b64), dtype="<f4")


def test_no_gap_coverage():
    for rows, mg in ((256, 128), (6144, 256), (300, 256), (7, 256)):
        x = np.ones((rows, 40), dtype=np.float32)
        g = inspect_tensor(x.shape, x, max_grid=mg)["grid"]
        assert g["row_block"] * (g["rows"] - 1) < rows <= g["row_block"] * g["rows"]
        assert g["rows"] <= mg
        rms = f32(g["rms"])
        assert rms.size == g["rows"] * g["cols"]
        assert np.allclose(rms, 1.0)  # every block saw data: no empty/gap blocks
        assert np.allclose(f32(g["maxabs"]), 1.0)


def test_planted_column_and_row():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.02, (512, 256)).astype(np.float32)
    x[:, 77] *= 10
    x[123, :] = 0
    x[200, :] *= 0.01
    r = inspect_tensor(x.shape, x)
    pats = {p["kind"]: p for p in r["patterns"]}
    assert pats["col_high"]["indices"][0] == 77 and pats["col_high"]["ranges"] == [[77, 78]]
    assert pats["col_high"]["ratio"] > 5
    assert pats["row_dead"]["indices"] == [123]
    assert pats["row_low"]["indices"] == [200]
    g = r["grid"]  # the outlier column survives block aggregation
    mx = f32(g["maxabs"]).reshape(g["rows"], g["cols"])
    assert mx[:, 77 // g["col_block"]].max() > 5 * np.median(mx)


def test_encoding_lengths_and_stats():
    x = np.arange(3000 * 10, dtype=np.float32).reshape(3000, 10) % 7 - 3
    r = inspect_tensor(x.shape, x, max_grid=64, max_profile=100)
    g = r["grid"]
    assert f32(g["mean"]).size == f32(g["rms"]).size == f32(g["maxabs"]).size == g["rows"] * g["cols"]
    rp = r["row_profile"]
    assert rp["bin"] == 30 and f32(rp["rms"]).size == 100
    assert r["col_profile"]["bin"] == 1 and f32(r["col_profile"]["rms"]).size == 10
    s = r["stats"]
    assert s["numel"] == x.size and s["min"] == -3 and s["max"] == 3 and s["maxabs"] == 3
    assert s["mean"] == pytest.approx(float(x.mean()), abs=1e-6)
    assert s["rms"] == pytest.approx(float(np.sqrt((x.astype(np.float64) ** 2).mean())), rel=1e-6)
    assert sum(r["histogram"]["counts"]) == x.size and len(r["histogram"]["edges"]) == 65
    assert any(p["kind"] == "discrete_levels" for p in r["patterns"])
    assert r["distinct_sample"] == 7


def test_nonfinite_sparse_and_1d():
    x = np.zeros((16, 16), dtype=np.float32)
    x[0, 0] = np.nan
    x[1, 1] = np.inf
    x[2, 2] = 2.0
    r = inspect_tensor(x.shape, x)
    assert r["stats"]["nonfinite_count"] == 2 and r["stats"]["maxabs"] == 2.0
    assert any(p["kind"] == "sparse" for p in r["patterns"])
    v = np.linspace(-1, 1, 50, dtype=np.float32)
    r = inspect_tensor(v.shape, v)
    assert (r["rows"], r["cols"]) == (1, 50)
    with pytest.raises(ValueError):
        inspect_tensor((0, 4), np.zeros(0, dtype=np.float32))


def test_group_structure_and_heavy_tail():
    x = np.random.default_rng(1).normal(0, 1, (64, 32)).astype(np.float32)
    x[16:32] *= 5
    r = inspect_tensor(x.shape, x, group_size=16)
    p = next(p for p in r["patterns"] if p["kind"] == "row_block_structure")
    assert p["indices"][0] == 1 and p["ratio"] > 3 and p["count"] == 4
    assert not any(p["kind"] == "row_block_structure" for p in inspect_tensor(x.shape, x)["patterns"])
    y = np.random.default_rng(2).normal(0, 1, (100, 100)).astype(np.float32)
    y[5, 5] = 1000
    h = next(p for p in inspect_tensor(y.shape, y)["patterns"] if p["kind"] == "heavy_tail")
    assert h["ratio"] > 50


def test_chunked_matches_single(monkeypatch):
    import model_viz.tensor_inspect as mod
    x = np.random.default_rng(3).normal(0, 1, (700, 90)).astype(np.float32)
    a = inspect_tensor(x.shape, x, max_grid=64)
    monkeypatch.setattr(mod, "CHUNK_ELEMS", 5000)
    b = inspect_tensor(x.shape, x, max_grid=64)
    for k in ("mean", "rms", "maxabs"):
        assert np.allclose(f32(a["grid"][k]), f32(b["grid"][k]), atol=1e-6)
    assert a["stats"]["rms"] == pytest.approx(b["stats"]["rms"])


def write_st(path, tensors):
    header, blobs, off = {}, [], 0
    for name, arr in tensors:
        raw = np.asarray(arr, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(np.shape(arr)), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


@pytest.fixture
def base(tmp_path):
    d = tmp_path / "models"
    d.mkdir()
    x = np.random.default_rng(0).normal(0, 1, (32, 16)).astype(np.float32)
    x[:, 3] *= 20
    rows = [(f"model.layers.0.mlp.experts.{e}.up_proj.weight", np.ones((2, 2))) for e in range(9)]
    write_st(d / "m.safetensors", [("model.layers.0.self_attn.q_proj.weight", x),
                                   ("model.layers.0.input_layernorm.weight", np.ones(16)),
                                   ("model.layers.0.self_attn.q_proj.input_global_scale", np.ones(()))] + rows)
    (d / "config.json").write_text(json.dumps({"hidden_size": 16, "num_attention_heads": 2,
                                               "num_hidden_layers": 1}))
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()
    t.join(5)


def req(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_catalog_endpoint(base):
    st, body = req(base + "/api/models/m/catalog")
    assert st == 200
    assert body["model"]["id"] == "m" and body["model"]["format"] == "safetensors"
    assert body["model"]["config"]["head_dim"] == 8
    assert body["tensor_count"] == 12 and body["layers"][0]["hidden_aux"] == 1
    assert any(i["kind"] == "family" and i["count"] == 9 for i in body["layers"][0]["items"])
    assert req(base + "/api/models/m/catalog?layer=0")[0] == 200
    assert req(base + "/api/models/m/catalog?layer=x")[0] == 400
    assert req(base + "/api/models/nope/catalog")[0] == 404
    assert req(base + "/api/models/m/catalog?layer=5")[1]["layers"] == []


def test_inspect_endpoint(base):
    name = "model.layers.0.self_attn.q_proj.weight"
    st, body = req(base + f"/api/models/m/inspect?tensor={name}")
    assert st == 200
    assert body["name"] == name and body["shape"] == [32, 16] and body["dtype"] == "F32"
    assert body["config"]["hidden_size"] == 16
    assert any(p["kind"] == "col_high" and p["indices"][0] == 3 for p in body["patterns"])
    assert req(base + f"/api/models/m/inspect?tensor={name}")[1]["stats"] == body["stats"]  # cached
    assert req(base + "/api/models/m/inspect?tensor=zzz")[0] == 404
    assert req(base + "/api/models/m/inspect?tensor=")[0] == 400
    assert req(base + "/api/models/m/inspect")[0] == 400
    assert req(base + f"/api/models/zz/inspect?tensor={name}")[0] == 404


def test_heavy_tail_needs_real_outlier_and_enough_elements():
    rng = np.random.default_rng(5)
    # tight gain vector: high kurtosis from two mild outliers but peak/RMS only about 1.6
    g = np.ones(5000, dtype=np.float32) + rng.normal(0, 0.001, 5000).astype(np.float32)
    g[[10, 20]] = 1.6
    r = inspect_tensor(g.shape, g)
    assert r["stats"]["kurtosis"] > 10
    assert not any(p["kind"] == "heavy_tail" for p in r["patterns"])
    # a real spike on a tiny tensor still is not reported
    s = rng.normal(0, 1, 1000).astype(np.float32)
    s[3] = 500
    assert not any(p["kind"] == "heavy_tail" for p in inspect_tensor(s.shape, s)["patterns"])
    # a real spike on a big tensor is
    b = rng.normal(0, 1, 8000).astype(np.float32)
    b[3] = 500
    assert any(p["kind"] == "heavy_tail" for p in inspect_tensor(b.shape, b)["patterns"])


def test_one_dimensional_ships_exact_signed_values():
    v = np.linspace(-1, 3, 300, dtype=np.float32)
    r = inspect_tensor(v.shape, v)
    assert np.array_equal(f32(r["values"]), v)
    assert "values" not in inspect_tensor((4, 5), np.ones(20, dtype=np.float32))
