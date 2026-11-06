import struct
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


def _gstr(s):
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def _gguf(path, name, shape, data, gtype):
    out = b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
    out += _gstr("general.architecture") + struct.pack("<I", 8) + _gstr("test")
    out += _gstr(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in reversed(shape))
    out += struct.pack("<IQ", gtype, 0)
    out += b"\0" * (-len(out) % 32)
    path.write_bytes(out + data)


def write_gguf(path, name, shape, values):
    _gguf(path, name, shape, struct.pack(f"<{len(values)}f", *values), 0)


def write_gguf_f16(path, name, shape, values):
    _gguf(path, name, shape, np.asarray(values, "<f2").tobytes(), 1)


@pytest.fixture
def gweb(tmp_path):
    d = tmp_path / "g"
    d.mkdir()
    v = list(np.arange(12) * 0.1)
    write_gguf(d / "g1.gguf", "blk.0.weight", (3, 4), v)
    write_gguf(d / "g2.gguf", "blk.0.weight", (3, 4), [-x - 1 for x in v])
    write_gguf_f16(d / "h16.gguf", "blk.0.weight", (3, 4), v)
    (d / "gbad.gguf").write_bytes(b"GGUF" + b"\x03\x00")
    (d / "gmagic.gguf").write_bytes(b"XXXX" + b"\0" * 40)
    big = np.random.RandomState(0).randn(100, 100).astype(np.float32).ravel()
    write_gguf(d / "big.gguf", "big", (100, 100), [float(x) for x in big])
    srv, url = _srv(d)
    yield url
    srv.shutdown()
    srv.server_close()


def test_gguf_shape_ok_and_deterministic(gweb):
    bodies = {}
    for m in ("g1", "h16"):
        st, body, _ = req(gweb + f"/api/models/{m}/shape")
        assert st == 200
        assert [t["name"] for t in body["tensors"]] == ["blk.0.weight"]
        for t in body["tensors"]:
            assert 1 <= len(t["points"]) <= MAX_POINTS
            assert all(c is not None and np.isfinite(c) for p in t["points"] for c in p)
        bodies[m] = body
    assert req(gweb + "/api/models/g1/shape")[1] == bodies["g1"]
    assert req(gweb + "/api/models/g2/shape")[1] != bodies["g1"]


def test_gguf_f16(gweb):
    a = req(gweb + "/api/models/g1/shape")[1]["tensors"][0]["points"]
    b = req(gweb + "/api/models/h16/shape")[1]["tensors"][0]["points"]
    assert len(a) == len(b)


def test_gguf_errors(gweb):
    assert req(gweb + "/api/models/gbad/shape")[0] == 422
    assert req(gweb + "/api/models/gmagic/shape")[0] == 422
    assert req(gweb + "/api/models/nope/shape")[0] == 404
    assert req(gweb + "/api/models/g1/shape")[0] == 200


def test_server_cap(gweb):
    st, body, _ = req(gweb + "/api/models/big/shape")
    assert st == 200
    assert all(len(t["points"]) <= MAX_POINTS for t in body["tensors"])


def test_shape_empty_tensor_web(web):
    st, body, _ = req(web + "/api/models/w/shape?tensor=")
    assert st == 400
    assert "tensor" in body["error"]
    # The empty check runs before the model lookup.
    assert req(web + "/api/models/nope/shape?tensor=")[0] == 400
    assert req(web + "/api/models/nope/shape?tensor=a")[0] == 404


def test_shape_repeated_with_blank_unchanged(web):
    st, body, _ = req(web + "/api/models/w/shape?tensor=a&tensor=")
    assert st == 200
    assert [t["name"] for t in body["tensors"]] == ["a"]


def test_shape_named_tensor_web(web):
    st, body, _ = req(web + "/api/models/w/shape?tensor=a")
    assert st == 200
    assert [t["name"] for t in body["tensors"]] == ["a"]
    assert req(web + "/api/models/w/shape?tensor=zzz")[0] == 404


def test_shape_empty_tensor_gguf(gweb):
    st, body, _ = req(gweb + "/api/models/g1/shape?tensor=")
    assert st == 400
    assert "tensor" in body["error"]
