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
    assert 'href="/api/models/good/tensors"' in body and ">good</a>" in body
    for i in ("bad", "g1", "empty"):
        assert f'href="/api/models/{i}/tensors"' not in body
        assert f"<li>{i} <span class=\"unreadable\">(unreadable:" in body


def test_view_empty_vs_valid(tmp_path):
    from model_viz.server import make_server
    from tests.test_server import A, write_st
    import threading
    (tmp_path / "empty.safetensors").write_bytes(b"")
    write_st(tmp_path / "ok.safetensors", [("a", A)])
    srv = make_server(tmp_path, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        _, body, _ = get(f"http://127.0.0.1:{srv.server_address[1]}/view")
    finally:
        srv.shutdown()
        srv.server_close()
    assert 'href="/api/models/ok/tensors"' in body
    assert "empty" in body and "unreadable" in body and "/api/models/empty/" not in body


def test_shared_stem_uses_resolved_entry(tmp_path):
    from model_viz.server import view_entries
    from tests.test_server import A, write_st
    write_st(tmp_path / "m.safetensors", [("a", A)])
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    assert view_entries(tmp_path) == [{"id": "m"}]


def test_view_post(base):  # noqa: F811
    st, _, h = get(base + "/view", "POST")
    assert st == 405 and h["Allow"] == "GET"


def test_escape():
    out = render_index([{"id": "a<b&c"}, {"id": "x/y"}])
    assert "a&lt;b&amp;c" in out and "a%3Cb%26c/tensors" in out
    assert "x%2Fy/tensors" in out and "a<b" not in out


def test_empty():
    out = render_index([])
    assert "No models found" in out and len(out.encode()) > 200


def test_error_escaped_no_link():
    out = render_index([{"id": "a<b>", "error": "bad <b> thing"}, {"id": "ok"}])
    assert "<b>" not in out and "a&lt;b&gt;" in out and "bad &lt;b&gt; thing" in out
    assert "unreadable" in out and "a%3Cb%3E" not in out
    assert '<a href="/api/models/ok/tensors">ok</a>' in out
