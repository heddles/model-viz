import urllib.error
import urllib.request

from model_viz.viewer import render_index
from tests.test_server import base  # noqa: F401


def get(url, method="GET"):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method=method)) as r:
            return r.status, r.read().decode(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), e.headers


def test_view(base):  # noqa: F811
    st, body, h = get(base + "/view")
    assert st == 200
    assert h["Content-Type"] == "text/html; charset=utf-8"
    assert len(body.encode()) > 200
    for i in ("good", "bad", "g1"):
        assert f'href="/api/models/{i}/tensors"' in body and f">{i}</a>" in body


def test_view_post(base):  # noqa: F811
    st, _, h = get(base + "/view", "POST")
    assert st == 405 and h["Allow"] == "GET"


def test_escape():
    out = render_index(["a<b&c", "x/y"])
    assert "a&lt;b&amp;c" in out and "a%3Cb%26c/tensors" in out
    assert "x%2Fy/tensors" in out and "a<b" not in out


def test_empty():
    out = render_index([])
    assert "No models found" in out and len(out.encode()) > 200
