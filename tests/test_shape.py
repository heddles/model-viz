import threading

import numpy as np
import pytest

from model_viz.server import make_server
from model_viz.shape import MAX_POINTS, model_shape, tensor_points
from test_server import req, write_st


def _srv(d):
    srv = make_server(d, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


@pytest.fixture
def web(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    write_st(d / "w.safetensors", [
        ("a", np.arange(12).reshape(3, 4)),
        ("e", np.zeros((0, 3))),
        ("n", [np.nan, np.inf, -np.inf, 1.0]),
        ("big", np.random.RandomState(0).randn(100, 100)),
        ("s", 3.0),
    ])
    write_st(d / "w2.safetensors", [
        ("a", -np.arange(12).reshape(3, 4)),
        ("e", np.zeros((0, 3))),
        ("n", [1.0, 2.0, 3.0, 4.0]),
        ("big", np.random.RandomState(1).randn(100, 100)),
        ("s", 4.0),
    ])
    (d / "bad.safetensors").write_bytes(b"x")
    srv, url = _srv(d)
    yield url
    srv.shutdown()
    srv.server_close()


def test_shape_ok_and_deterministic(web):
    st, body, _ = req(web + "/api/models/w/shape")
    assert st == 200
    assert [t["name"] for t in body["tensors"]] == ["a", "e", "n", "big", "s"]
    for t in body["tensors"]:
        assert 1 <= len(t["points"]) <= MAX_POINTS
        assert all(c is not None and np.isfinite(c) for p in t["points"] for c in p)
    assert req(web + "/api/models/w/shape")[1] == body
    assert req(web + "/api/models/w2/shape")[1] != body


def test_cap():
    assert len(tensor_points((1000, 1000), np.arange(10**6, dtype=np.float32))) == MAX_POINTS


def test_model_shape_plain(tmp_path):
    write_st(tmp_path / "a.safetensors", [("t", [1.0, 2.0])])
    import json
    json.dumps(model_shape(tmp_path / "a.safetensors"), allow_nan=False)


def test_errors(web):
    assert req(web + "/api/models/nope/shape")[0] == 404
    assert req(web + "/api/models/bad/shape")[0] == 422
    assert req(web + "/api/models/w/shape")[0] == 200


def test_scaled_weights_differ(tmp_path):
    write_st(tmp_path / "a.safetensors", [("t", [1.0, 2.0, 3.0, 4.0])])
    write_st(tmp_path / "b.safetensors", [("t", [2.0, 4.0, 6.0, 8.0])])
    assert model_shape(tmp_path / "a.safetensors") != model_shape(tmp_path / "b.safetensors")
