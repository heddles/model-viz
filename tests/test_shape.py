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

# ---- nonfinite_count (issue 35) ----
from model_viz import readers
from model_viz.readers import Bf16Values, count_nonfinite
from model_viz.shape import sample_tensor


def _both(url, name):
    st, full, _ = req(url + "/api/models/w/shape")
    st2, one, _ = req(url + f"/api/models/w/shape?tensor={name}")
    return ({t["name"]: t for t in full["tensors"]}[name], one["tensors"][0])


def test_http_counts_match_tensors(web):
    stats = {t["name"]: t for t in req(web + "/api/models/w/tensors")[1]}
    for name in ("n", "a", "e", "s", "big"):
        for t in _both(web, name):
            assert type(t["nonfinite_count"]) is int
            assert t["nonfinite_count"] == stats[name]["nonfinite_count"]
            assert all(np.isfinite(c) for p in t["points"] for c in p)
    assert _both(web, "n")[0]["nonfinite_count"] == 3
    assert _both(web, "e")[1]["points"] == [[0, 0, 0]]
    st, body, _ = req(web + "/api/models/w/shape?tensor=n&tensor=a")
    assert [t["name"] for t in body["tensors"]] == ["n", "a"]


def test_direct_mixed_and_allnan():
    pts, bad = sample_tensor((4,), np.array([1, np.nan, np.inf, -np.inf], dtype="<f4"))
    assert bad == 3 and len(pts) == 1 and all(np.isfinite(c) for c in pts[0])
    assert sample_tensor((10,), np.full(10, np.nan)) == ([[0.0, 0.0, 0.0]], 10)
    assert tensor_points((10,), np.full(10, np.nan)) == [[0.0, 0.0, 0.0]]
    assert sample_tensor((0, 3), np.zeros((0, 3))) == ([[0.0, 0.0, 0.0]], 0)


def test_finite_unchanged():
    v = np.arange(12, dtype="<f4").reshape(3, 4)
    pts, bad = sample_tensor((3, 4), v)
    f = v.reshape(-1).astype(np.float64)
    assert bad == 0
    assert [p[2] for p in pts] == [float(np.sign(a) * np.log1p(min(abs(a), 1e3) / 1e-3) / np.log1p(1e6)) for a in f]


def test_nonfinite_outside_samples():
    from model_viz.shape import _grid_indices
    n = 40000
    v = np.arange(n, dtype="<f4")
    ri, ci = _grid_indices(1, n)
    sampled = set((ri[:, None] * n + ci[None, :]).ravel().tolist())
    free = [i for i in range(n) if i not in sampled][:10]
    v[free] = np.nan
    pts, bad = sample_tensor((n,), v)
    assert bad == 10 and len(pts) == MAX_POINTS
    assert all(np.isfinite(c) for p in pts for c in p)


def test_grid_structure():
    pts = tensor_points((128, 128), np.arange(16384, dtype="<f4").reshape(128, 128))
    assert len(pts) == 16384
    for k in range(3):
        col = [p[k] for p in pts]
        assert max(col) > min(col)
    assert len({p[0] for p in pts}) > 1


def test_1d_strip():
    pts = tensor_points((256,), np.arange(256, dtype="<f4"))
    assert len(pts) >= 64 and len({tuple(p) for p in pts}) >= 32


def test_single_outlier_visible():
    from model_viz.shape import _grid_indices
    base = np.fromfunction(lambda i, j: (i + j) / 600.0, (128, 128), dtype="<f4").astype("<f4")
    spiked = base.copy()
    spiked[77, 53] += 2.0
    assert tensor_points((128, 128), base) != tensor_points((128, 128), spiked)
    big = np.zeros((300, 300), dtype="<f4")
    ri, ci = _grid_indices(300, 300)
    un = next(i for i in range(300) if i not in set(ri.tolist()))
    o = big.copy()
    o[un, 5] = 2.0
    assert tensor_points((300, 300), big) == tensor_points((300, 300), o)
    o = big.copy()
    o[ri[5], ci[7]] = 2.0
    assert tensor_points((300, 300), big) != tensor_points((300, 300), o)


def test_magnitude_not_normalized():
    v = np.arange(1, 101, dtype="<f4").reshape(10, 10)
    a, b = tensor_points((10, 10), v), tensor_points((10, 10), v * 10)
    assert a != b and max(abs(p[2]) for p in b) > max(abs(p[2]) for p in a)


def test_deterministic():
    v = np.random.default_rng(0).standard_normal((300, 200)).astype("<f4")
    assert tensor_points((300, 200), v) == tensor_points((300, 200), v)


def test_tall_and_wide_budget():
    for sh in ((50000, 4), (4, 50000)):
        pts = tensor_points(sh, np.arange(200000, dtype="<f4").reshape(sh))
        assert len(pts) == MAX_POINTS
        assert all(0 <= p[0] <= 1 and 0 <= p[1] <= 1 for p in pts)


def test_bf16_chunked(monkeypatch):
    monkeypatch.setattr(readers, "STATS_CHUNK", 7)
    f = np.arange(30, dtype="<f4")
    f[[0, 6, 7, 29]] = [np.nan, np.inf, -np.inf, np.nan]
    st = (f.view("<u4") >> 16).astype("<u2")
    assert count_nonfinite(Bf16Values(st)) == 4
    assert count_nonfinite(f) == 4
    assert sample_tensor((30,), Bf16Values(st))[1] == 4


def test_gguf_nonfinite(tmp_path):
    d = tmp_path / "g"
    d.mkdir()
    write_gguf(d / "w.gguf", "x", (4,), [1.0, float("nan"), float("inf"), 2.0])
    srv, url = _srv(d)
    try:
        t = req(url + "/api/models/w/shape")[1]["tensors"][0]
        assert t["nonfinite_count"] == 2
    finally:
        srv.shutdown()
        srv.server_close()
