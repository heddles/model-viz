import struct
import threading
import urllib.error
import urllib.request

import pytest

from model_viz.render import render_png
from model_viz.server import make_server
from test_server import req, write_st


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
