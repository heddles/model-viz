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
    assert 'href="/view/good"' in body and ">good</a>" in body
    for i in ("bad", "g1", "empty"):
        assert f'href="/view/{i}"' not in body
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
    assert 'href="/view/ok"' in body
    assert "empty" in body and "unreadable" in body and "/view/empty" not in body


def test_shared_stem_uses_resolved_entry(tmp_path):
    from model_viz.server import view_entries
    from tests.test_server import A, write_st
    write_st(tmp_path / "m.safetensors", [("a", A)])
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    from model_viz.server import resolve
    ids = {e["id"] for e in view_entries(tmp_path)}
    assert ids == {"m.safetensors", "m.gguf"}
    assert all(resolve(tmp_path, i) is not None for i in ids)


def test_view_post(base):  # noqa: F811
    st, _, h = get(base + "/view", "POST")
    assert st == 405 and h["Allow"] == "GET"


def test_escape():
    out = render_index([{"id": "a<b&c"}, {"id": "x/y"}])
    assert "a&lt;b&amp;c" in out and "/view/a%3Cb%26c" in out
    assert "/view/x%2Fy" in out and "a<b" not in out


def test_empty():
    out = render_index([])
    assert "No models found" in out and len(out.encode()) > 200


def test_error_escaped_no_link():
    out = render_index([{"id": "a<b>", "error": "bad <b> thing"}, {"id": "ok"}])
    assert "<b>" not in out and "a&lt;b&gt;" in out and "bad &lt;b&gt; thing" in out
    assert "unreadable" in out and "a%3Cb%3E" not in out
    assert '<a href="/view/ok">ok</a>' in out


def _local(tmp_path, files):
    import threading
    from model_viz.server import make_server
    from tests.test_server import write_st
    for n, t in files.items():
        if t is None:
            (tmp_path / n).write_bytes(b"GGUF")
        else:
            write_st(tmp_path / n, t)
    srv = make_server(tmp_path, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_view_model_page(base):  # noqa: F811
    st, body, h = get(base + "/view/good")
    assert st == 200 and h["Content-Type"] == "text/html; charset=utf-8"
    for n in ("a", "b"):
        assert f'<img src="/api/models/good/render.png?tensor={n}"' in body
    assert "float" in body.lower() or "F32" in body
    assert "2×3" in body and "<td>2</td>" in body or "2×3" in body


def test_view_model_quoting(tmp_path):
    srv, url = _local(tmp_path, {"my model.safetensors": [("layer/0 w<x>", [1.0, 2.0])]})
    try:
        st, body, _ = get(url + "/view/my%20model")
    finally:
        srv.shutdown()
        srv.server_close()
    assert st == 200
    assert 'src="/api/models/my%20model/render.png?tensor=layer%2F0%20w%3Cx%3E"' in body
    assert "layer/0 w&lt;x&gt;" in body and "<x>" not in body


def test_view_suffixed_id(tmp_path):
    from tests.test_server import A
    srv, url = _local(tmp_path, {"m.safetensors": [("a", A)], "m.gguf": None})
    try:
        _, idx, _ = get(url + "/view")
        st, _, _ = get(url + "/view/m.safetensors")
        st2, _, _ = get(url + "/view/m.gguf")
    finally:
        srv.shutdown()
        srv.server_close()
    assert 'href="/view/m.safetensors"' in idx and "<li>m.gguf " in idx
    assert st == 200 and st2 == 422


def test_view_model_errors(base):  # noqa: F811
    for path, want in (("bad", 422), ("empty", 422), ("nope", 404), ("%3Cscript%3E", 404)):
        st, body, h = get(f"{base}/view/{path}")
        assert st == want and h["Content-Type"].startswith("text/html")
        assert "<script>" not in body
        st, body, _ = get(f"{base}/view/{path}", "HEAD")
        assert st == want and body == ""


def test_view_model_cache(tmp_path):
    from tests.test_server import A
    srv, url = _local(tmp_path, {"good.safetensors": [("a", A)]})
    try:
        get(url + "/view/good")
        get(url + "/api/models/good/tensors")
        n = len(srv.stats_cache)
    finally:
        srv.shutdown()
        srv.server_close()
    assert n == 1


def test_styled_cards_large_images():
    import re
    from model_viz.viewer import render_index, render_model

    rows = [{"name": "w<1>", "dtype": "f32", "shape": [2, 2], "mean": 0.5, "std": 1.0,
             "l2_norm": 2.0, "zero_fraction": 0.0, "nonfinite_count": 0}]
    for page in (render_index([]), render_model("s1", rows)):
        assert "<style" in page
        assert "http://" not in page.replace("http://www.w3.org", "")
        assert "<script" not in page or '<script src="/static/viewer.js"' in page
    page = render_model("s1", rows)
    assert '<section class="tensor">' in page and "<h2>w&lt;1&gt;</h2>" in page
    assert "render.png" in page and "image-rendering:pixelated" in page
    assert int(re.search(r"section\.tensor img\{[^}]*?width:(\d+)px", page).group(1)) >= 256


def test_3d_markup(base):  # noqa: F811
    import re
    st, body, _ = get(base + "/view/good")
    assert st == 200
    assert "<canvas" in body and '<script src="/static/viewer.js"' in body
    assert body.count("<option") == 2
    for tag in re.findall(r"<script[^>]*src=\"([^\"]*)\"", body):
        assert tag.startswith("/") and "://" not in tag
    assert "https://" not in body and "http://" not in body


def test_3d_escaping_and_empty(tmp_path):
    import threading
    from urllib.parse import quote
    from model_viz.server import make_server
    from tests.test_server import A, write_st
    mid = "my model%1"
    write_st(tmp_path / f"{mid}.safetensors", [('a<b>"&', A)])
    write_st(tmp_path / "none.safetensors", [])
    srv = make_server(tmp_path, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        b = f"http://127.0.0.1:{srv.server_address[1]}"
        st, body, _ = get(b + "/view/" + quote(mid, safe=""))
        assert st == 200
        assert "<option value=\"a&lt;b&gt;&quot;&amp;\">" in body
        assert "<b>" not in body
        assert f'data-model="{quote(mid, safe="")}"' in body
        st, body, _ = get(b + "/view/none")
        assert 'id="gl"' not in body and "No tensors." in body
        assert 'id="sculpture-gl"' in body
    finally:
        srv.shutdown()
        srv.server_close()


def test_static_js(base):  # noqa: F811
    import http.client
    from pathlib import Path
    st, body, h = get(base + "/static/viewer.js")
    assert st == 200 and h["Content-Type"].startswith("application/javascript")
    low = body.lower()
    for s in ('getcontext("webgl")', "pointerdown", "pointermove", "pointerup", "/shape?tensor="):
        assert s in low
    st, body, _ = get(base + "/static/viewer.js", "HEAD")
    assert st == 200 and body == ""
    assert get(base + "/static/viewer.js", "POST")[0] == 405
    host, port = base[len("http://"):].split(":")
    for p in ("/static/../server.py", "/static/..%2fserver.py", "/static/nope.js", "/static/", "/static/viewer.js/"):
        c = http.client.HTTPConnection(host, int(port))
        c.request("GET", p)
        assert c.getresponse().status == 404, p
        c.close()
    root = Path(__file__).parent.parent
    assert (root / "src/model_viz/static/viewer.js").exists()
    assert "static/*.js" in (root / "pyproject.toml").read_text()


def test_sculpture_section_and_static(tmp_path):
    srv, url = _local(tmp_path, {"my model.safetensors": [("a", [1.0])], "e.safetensors": []})
    try:
        st, body, _ = get(url + "/view/my%20model")
        _, empty, _ = get(url + "/view/e")
        st2, js, _ = get(url + "/static/sculpture.js")
    finally:
        srv.shutdown()
        srv.server_close()
    assert st == 200 and st2 == 200 and "sculpture-status" in js
    assert '<canvas id="sculpture-gl"' in body and 'data-model="my%20model"' in body
    assert "<h2>Model sculpture</h2>" in body and 'id="sculpture-status"' in body
    assert '<script src="/static/sculpture.js"' in body
    assert 'id="sculpture-gl"' in empty


def _sculpture_url(body):
    import html
    import re
    return html.unescape(re.search(r'data-sculpture-url="([^"]*)"', body).group(1))


def test_sculpture_url_attr(tmp_path):
    import json
    import threading
    from model_viz.server import make_server
    from tests.test_server import write_st
    from tests.test_sculpture import model
    write_st(tmp_path / "m.safetensors", model(1))
    srv = make_server(tmp_path, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    root = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, body, _ = get(root + "/view/m")
        assert st == 200
        u = _sculpture_url(body)
        assert u == "/api/models/m/sculpture"
        st, sb, _ = get(root + u)
    finally:
        srv.shutdown()
        srv.server_close()
    assert st == 200 and len(json.loads(sb)["vertices"]) >= 1


def test_sculpture_url_quoted(tmp_path):
    import json
    from tests.test_sculpture import model
    srv, url = _local(tmp_path, {"a b&c.safetensors": model(2)})
    try:
        st, body, _ = get(url + "/view/a%20b%26c")
        assert st == 200
        u = _sculpture_url(body)
        assert "%20" in u and "%26" in u and "a b" not in u
        assert 'data-sculpture-url="/api/models/a%20b%26c/sculpture"' in body
        st, sb, _ = get(url + u)
    finally:
        srv.shutdown()
        srv.server_close()
    assert st == 200 and len(json.loads(sb)["vertices"]) >= 1


def test_sculpture_js_uses_attr(base):  # noqa: F811
    st, js, _ = get(base + "/static/sculpture.js")
    assert st == 200
    assert "data-sculpture-url" in js and "fetch(url)" in js
    assert '"/api/models/"' not in js
    assert "Could not load sculpture (" in js and "missing data-sculpture-url" in js
