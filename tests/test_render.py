import struct
import threading
import urllib.error
import urllib.request

import pytest

from model_viz.render import SIZE, render_png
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


# ---- G10: filled, shaded height-field ----
import time
import zlib

import numpy as np


def decode(png):
    w, h = struct.unpack(">II", png[16:24])
    pos, idat = 8, b""
    while pos < len(png):
        n = struct.unpack(">I", png[pos : pos + 4])[0]
        if png[pos + 4 : pos + 8] == b"IDAT":
            idat += png[pos + 8 : pos + 8 + n]
        pos += 12 + n
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + w * 3)
    assert (raw[:, 0] == 0).all()
    return raw[:, 1:].reshape(h, w, 3)


def ramp():
    n = 128
    return [[i / (n - 1), j / (n - 1), (i + j) / (2 * (n - 1)) * 0.05] for i in range(n) for j in range(n)]


def bias():
    return [[0.0, i / 255, 0.02 * np.sin(i / 20)] for i in range(256)]


def ink(img):
    flat = img.reshape(-1, 3)
    return flat[(flat != 255).any(axis=1)]


def bbox(img):
    m = (img != 255).any(axis=2)
    r, c = np.where(m)
    return r.max() - r.min() + 1, c.max() - c.min() + 1, m


def test_size_ihdr():
    for pts in (ramp(), bias(), [[0.5, 0.5, 0.0]], [], [[float("nan"), 2.0, 5.0]]):
        w, h = struct.unpack(">II", render_png(pts)[16:24])
        assert w >= 256 and h >= 256


def test_surface_filled():
    img = decode(render_png(ramp()))
    h, w, m = bbox(img)
    assert h >= 64 and w >= 64
    assert m.sum() / (h * w) >= 0.9


def test_ribbon_for_1d():
    h, w, _ = bbox(decode(render_png(bias())))
    assert h >= 16 and w >= 16


def _levels(pts):
    k = ink(decode(render_png(pts)))
    q = [tuple(r) for r in (k >> 4)]
    _, counts = np.unique(np.array(q), axis=0, return_counts=True)
    top2 = np.sort(counts)[::-1][:2].sum() / len(q)
    return len(counts), top2


def test_colour_levels():
    n, top2 = _levels(ramp())
    assert n >= 8 and top2 <= 0.8
    n, top2 = _levels(bias())
    assert n >= 3 and top2 <= 0.8


def test_grid_with_holes():
    pts = [p for k, p in enumerate(ramp()) if k % 10 != 3 and not (p[0] < 0.02)]
    h, w, _ = bbox(decode(render_png(pts)))
    assert h >= 64 and w >= 64


def test_deterministic_and_fast():
    pts = ramp()
    t0 = time.monotonic()
    a = render_png(pts)
    assert time.monotonic() - t0 < 1.0
    assert a == render_png(pts)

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
        raw = np.frombuffer(zlib.decompress(png[i + 4:i + 4 + n]), dtype=np.uint8).reshape(SIZE, 1 + SIZE * 3)[:, 1:].reshape(SIZE, SIZE, 3)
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


def test_size_param_ignored(base):
    u = base + "/api/models/s/render.png?tensor=a%20b%2Fc.weight"
    st0, b0, _ = get(u)
    assert st0 == 200
    for extra in ("size=99999999", "size=0", "size=abc", "size=1&size=2"):
        st, b, h = get(u + "&" + extra)
        assert st == 200 and h["Content-Type"] == "image/png"
        assert b.startswith(b"\x89PNG\r\n\x1a\n") and b == b0
        assert struct.unpack(">II", b[16:24]) == struct.unpack(">II", b0[16:24])


import struct as _st
import zlib as _zl

from model_viz.render import render_png as _rp


def _pts(r, c):
    return [[i / max(r - 1, 1), j / max(c - 1, 1), ((i + j) % 5) / 2 - 1] for i in range(r) for j in range(c)]


@pytest.mark.parametrize("w,h", [(1, 1), (1, 300), (300, 1), (100, 300), (300, 100), (256, 256), (4096, 4096)])
@pytest.mark.parametrize("shape", [(5, 6), (1, 50)])
def test_render_dims_ihdr(w, h, shape):
    b = _rp(_pts(*shape), w, h)
    assert _st.unpack(">II", b[16:24]) == (w, h)
    n = _st.unpack(">I", b[33:37])[0]
    assert len(_zl.decompress(b[41 : 41 + n])) == h * (1 + 3 * w)


def test_render_small_paths_and_compat():
    for pts in (_pts(3, 3), _pts(1, 50), [[0.1, 0.9, 0.5], [0.7, 0.2, -1]], []):
        for w, h in ((3, 3), (40, 17), (2, 2)):
            assert _st.unpack(">II", _rp(pts, w, h)[16:24]) == (w, h)
        assert _rp(pts) == _rp(pts, 256, 256)
    assert _rp(_pts(5, 6), 50, 60) == _rp(_pts(5, 6), 50, 60) != _rp(_pts(5, 6), 60, 50)
