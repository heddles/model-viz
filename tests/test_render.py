import struct
import threading
import urllib.error
import urllib.request

import pytest

from model_viz.render import render_png
from model_viz.server import make_server
from test_server import req, write_gguf, write_st


def test_render_png_basics():
    b = render_png([[0.0, 0.0, -1.0], [1.0, 1.0, 1.0]])
    assert b.startswith(b"\x89PNG\r\n\x1a\n")
    w, h = struct.unpack(">II", b[16:24])
    assert w > 0 and h > 0
    assert b == render_png([[0.0, 0.0, -1.0], [1.0, 1.0, 1.0]])
    assert b != render_png([[0.0, 0.0, 1.0], [1.0, 1.0, -1.0]])
    assert render_png([]).startswith(b"\x89PNG")
    assert render_png([[float("nan"), 2.0, 5.0]]).startswith(b"\x89PNG")


@pytest.fixture
def base(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    write_st(d / "s.safetensors", [("a b/c.weight", [[1.0, 2.0], [3.0, 4.0]]), ("p%q", [[9.0, 0.1], [0.0, -3.0]])])
    (d / "bad.safetensors").write_bytes(struct.pack("<Q", 1 << 60) + b"{}")
    srv = make_server(d, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def get(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def test_route(base):
    st, body, h = get(base + "/api/models/s/render.png?tensor=a%20b%2Fc.weight")
    assert st == 200 and h["Content-Type"] == "image/png"
    assert int(h["Content-Length"]) == len(body) and body.startswith(b"\x89PNG\r\n\x1a\n")
    assert get(base + "/api/models/s/render.png?tensor=a%20b%2Fc.weight")[1] == body
    st2, body2, _ = get(base + "/api/models/s/render.png?tensor=p%25q")
    assert st2 == 200 and body2 != body


def test_errors(base):
    for url, code in [
        ("/api/models/s/render.png", 400),
        ("/api/models/s/render.png?tensor=", 400),
        ("/api/models/s/render.png?tensor=nope", 404),
        ("/api/models/zz/render.png?tensor=x", 404),
        ("/api/models/bad/render.png?tensor=x", 422),
    ]:
        assert req(base + url)[0] == code
    assert req(base + "/api/models")[0] == 200


def _serve(d):
    srv = make_server(d, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_missing_tensor_lists_names(base):
    for q in ("", "?tensor="):
        st, body, h = req(base + "/api/models/s/render.png" + q)
        assert st == 400 and h["Content-Type"] == "application/json"
        assert body == {"error": "missing tensor parameter", "tensors": ["a b/c.weight", "p%q"]}


def test_unknown_tensor_json(base):
    st, body, h = req(base + "/api/models/s/render.png?tensor=nope")
    assert st == 404 and h["Content-Type"] == "application/json"
    assert body == {"error": "unknown tensor"}


@pytest.mark.parametrize("count,trunc", [(50, False), (51, True)])
def test_missing_tensor_limit(tmp_path, count, trunc):
    names = [f"t{i:03d}" for i in range(count)]
    write_st(tmp_path / "big.safetensors", [(n, [[1.0]]) for n in names])
    srv, url = _serve(tmp_path)
    try:
        st, body, _ = req(url + "/api/models/big/render.png")
    finally:
        srv.shutdown()
        srv.server_close()
    assert st == 400 and body["tensors"] == names[:50]
    assert ("truncated" in body) == trunc
    assert body.get("truncated", True) is True


def test_gguf_render_errors(tmp_path):
    write_gguf(tmp_path / "g.gguf", [(f"w{i}", [2, 2], 0) for i in range(51)])
    srv, url = _serve(tmp_path)
    try:
        st, body, _ = req(url + "/api/models/g/render.png")
        assert st == 400 and body["tensors"] == [f"w{i}" for i in range(50)] and body["truncated"] is True
        st, body, h = req(url + "/api/models/g/render.png?tensor=nope")
        assert st == 404 and body == {"error": "unknown tensor"} and h["Content-Type"] == "application/json"
        assert req(url + "/api/models/zz/render.png")[0] == 404
    finally:
        srv.shutdown()
        srv.server_close()


def _ramp_png(scale=1.0, spike=False):
    import numpy as np
    from model_viz.shape import tensor_points

    v = (np.linspace(0.01, 1.0, 128 * 128, dtype="<f4") * scale).reshape(128, 128)
    if spike:
        v[64, 64] = 2.0
    return render_png(tensor_points((128, 128), v))


def _diff_frac(a, b):
    import zlib
    import numpy as np

    def px(png):
        i = png.index(b"IDAT")
        n = struct.unpack(">I", png[i - 4:i])[0]
        raw = np.frombuffer(zlib.decompress(png[i + 4:i + 4 + n]), dtype=np.uint8).reshape(64, 1 + 64 * 3)[:, 1:].reshape(64, 64, 3)
        return raw
    return float((px(a) != px(b)).any(axis=2).mean())


def test_outlier_visible():
    assert _diff_frac(_ramp_png(), _ramp_png(spike=True)) >= 0.001


def test_x10_scale_visible():
    assert _diff_frac(_ramp_png(), _ramp_png(10.0)) >= 0.002


def test_ramp_deterministic():
    assert _ramp_png(spike=True) == _ramp_png(spike=True)


def test_collision_largest_wins_ties_later():
    a = render_png([[0.5, 0.5, 0.9], [0.5, 0.5, 0.1]])
    assert a == render_png([[0.5, 0.5, 0.9]])
    assert render_png([[0.5, 0.5, 0.3], [0.5, 0.5, -0.3]]) == render_png([[0.5, 0.5, -0.3]])
