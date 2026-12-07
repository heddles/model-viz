import urllib.error
import urllib.request

from model_viz.viewer import render_index, render_model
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
    from model_viz.server import make_server, view_entries
    from tests.test_server import A, write_st
    write_st(tmp_path / "m.safetensors", [("a", A)])
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    from model_viz.server import resolve
    srv = make_server(tmp_path, 0)
    try:
        ids = {e["id"] for e in view_entries(srv)}
    finally:
        srv.server_close()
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
    import json
    import re
    st, body, h = get(base + "/view/good")
    assert st == 200 and h["Content-Type"] == "text/html; charset=utf-8"
    cat = json.loads(re.search(r'<script type="application/json" id="catalog">(.*?)</script>', body, re.S).group(1))
    names = [it["name"] for ly in cat["layers"] for it in ly["items"]]
    assert sorted(names) == ["a", "b"]
    assert "render.png?tensor=" in body and "<img src=" not in body
    assert "<option" in body and "Heatmap" in body and "Raw render" in body


def test_view_model_quoting(tmp_path):
    srv, url = _local(tmp_path, {"my model.safetensors": [("layer/0 w<x>", [1.0, 2.0])]})
    try:
        st, body, _ = get(url + "/view/my%20model")
    finally:
        srv.shutdown()
        srv.server_close()
    assert st == 200 and 'data-render-url="/api/models/my%20model/render.png?tensor="' in body
    assert "<x>" not in body and "w\\u003cx\\u003e" in body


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
    rows = [{"name": "w<1>", "dtype": "f32", "shape": [2, 2]}]
    for page in (render_index([]), render_model("s1", rows)):
        assert "<style" in page and "/static/app.css" in page
        assert "http://" not in page.replace("http://www.w3.org", "")
        assert "onclick" not in page and "onload" not in page
    page = render_model("s1", rows)
    assert "render.png" in page and "<w" not in page
    assert "image-rendering" in _css()


def _css():
    from pathlib import Path
    return (Path(__file__).parent.parent / "src/model_viz/static/app.css").read_text()


def test_3d_markup(base):  # noqa: F811
    import re
    st, body, _ = get(base + "/view/good")
    assert st == 200
    assert "<canvas" in body and '<script src="/static/viewer.js"' in body
    for tag in re.findall(r"<script[^>]*src=\"([^\"]*)\"", body):
        assert tag.startswith("/") and "://" not in tag
    assert "https://" not in body and "http://" not in body


def test_3d_escaping_and_empty(tmp_path):
    import json
    import re
    import threading
    from urllib.parse import quote
    from model_viz.server import make_server
    from tests.test_server import A, write_st
    mid = "my model%1"
    write_st(tmp_path / f"{mid}.safetensors", [('a<b>"&</script>', A)])
    write_st(tmp_path / "none.safetensors", [])
    srv = make_server(tmp_path, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        b = f"http://127.0.0.1:{srv.server_address[1]}"
        st, body, _ = get(b + "/view/" + quote(mid, safe=""))
        assert st == 200
        assert "<b>" not in body and body.count("</script>") == body.count("<script")
        cat = json.loads(re.search(r'id="catalog">(.*?)</script>', body, re.S).group(1))
        assert cat["layers"][0]["items"][0]["name"] == 'a<b>"&</script>'
        assert f'data-model="{quote(mid, safe="")}"' in body
        st, body, _ = get(b + "/view/none")
        assert 'id="gl"' not in body and "No tensors." in body
        assert 'class="terrain-gl"' in body and "/sculpture" not in body
    finally:
        srv.shutdown()
        srv.server_close()


def test_static_js(base):  # noqa: F811
    import http.client
    from pathlib import Path
    st, body, h = get(base + "/static/viewer.js")
    assert st == 200 and h["Content-Type"].startswith("application/javascript")
    low = body.lower()
    for s in ('getcontext("webgl")', "pointerdown", "pointermove", "pointerup"):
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


def test_terrain_section(tmp_path):
    srv, url = _local(tmp_path, {"my model.safetensors": [("a", [1.0])]})
    try:
        _, body, _ = get(url + "/view/my%20model")
    finally:
        srv.shutdown()
        srv.server_close()
    assert "<canvas" in body and "/static/terrain.js" in body and "/terrain" in body
    assert 'data-terrain-url="/api/models/my%20model/terrain"' in body
    assert "/sculpture" not in body


def test_terrain_js(base):  # noqa: F811
    st, js, h = get(base + "/static/terrain.js")
    assert st == 200 and h["Content-Type"].startswith("application/javascript")
    assert "pointerdown" in js and "wheel" in js and "webgl" in js and "sculpture" not in js
    assert get(base + "/static/sculpture.js")[0] == 404
    assert "d.note" in js and "No terrain for this model." in js
    assert "item.d.note" in js and "Median RMS" in js


def test_view_links_resolve(tmp_path):
    import re
    from tests.test_server import A
    srv, url = _local(tmp_path, {"a.safetensors": [("a", A)], "a.gguf": None, "b.safetensors": [("a", A)]})
    try:
        _, idx, _ = get(url + "/view")
        links = re.findall(r'href="(/view/[^"]*)"', idx)
        assert "/view/a.safetensors" in links and len(links) >= 2
        for l in links:
            assert get(url + l)[0] == 200, l
    finally:
        srv.shutdown()
        srv.server_close()


def test_index_compare_link(tmp_path):
    from tests.test_server import A
    srv, url = _local(tmp_path, {"a.safetensors": [("a", A)], "b.safetensors": [("a", A)]})
    try:
        _, idx, _ = get(url + "/view")
    finally:
        srv.shutdown()
        srv.server_close()
    assert "/compare?a=" in idx and '<form action="/compare"' in idx


def test_header_only_markup_and_lazy_groups(base):  # noqa: F811
    st, body, _ = get(base + "/view/good")
    assert st == 200
    assert "<img src=" not in body and '<details class="layer-group"' not in body and 'data-stat="mean"' not in body
    assert 'data-status-url="/api/models/good/terrain/status"' in body


def test_static_scripts_progress_hooks(base):  # noqa: F811
    st, js, _ = get(base + "/static/terrain.js")
    assert st == 200 and "data-status-url" in js and "tensors" in js and "left" in js
    st, js, _ = get(base + "/static/model.js")
    assert st == 200 and "data-src" in js and "/tensors" in js and "toggle" in js


def test_layer_filter():
    from model_viz.viewer import render_model
    rows = [{"name": f"model.layers.{i}.w", "dtype": "F32", "shape": [2]} for i in (0, 1)]
    rows.append({"name": "embed.weight", "dtype": "F32", "shape": [2]})
    h = render_model("a b", rows, 1)
    assert "model.layers.1." in h and "model.layers.0." not in h and "embed.weight" not in h
    assert "Layer 1" in h and 'href="/view/a%20b"' in h
    assert render_model("a b", rows) == render_model("a b", rows, None)
    assert "model.layers.0." in render_model("a b", rows)


def _hf64(layers=5, ridge=False, step_from=None):
    import numpy as np
    r = np.random.default_rng(0)
    h = 64
    t = [("model.embed_tokens.weight", r.normal(size=(20, h)))]
    for i in range(layers):
        p = f"model.layers.{i}."
        s = 10.0 if step_from is not None and i >= step_from else 1.0
        mats = {"self_attn.q_proj.weight": (h, h), "mlp.gate_proj.weight": (2 * h, h),
                "mlp.down_proj.weight": (h, 2 * h)}
        for n, shp in mats.items():
            a = r.normal(size=shp) * s
            if ridge:
                if shp[1] == h:
                    a[:, 40:56] *= 5
                else:
                    a[40:56, :] *= 5
            t.append((p + n, a))
    return t


def _page(tmp_path, tensors):
    import json
    import urllib.request
    srv, base = _local(tmp_path, {"m.safetensors": tensors})
    try:
        s = json.load(urllib.request.urlopen(base + "/api/models/m/terrain")).get("summary")
        with urllib.request.urlopen(base + "/view/m") as resp:
            return resp.status, resp.read().decode(), s
    finally:
        srv.shutdown()


def test_findings_ridge(tmp_path):
    st, body, s = _page(tmp_path, _hf64(ridge=True))
    assert s["ridges"], s
    assert st == 200 and "1 ridge found." in body and "No ridges found." not in body
    a, b = s["ridges"][0]["channels"]
    assert f"Ridge: channels {a} to {b}" in body


def test_findings_step(tmp_path):
    st, body, s = _page(tmp_path, _hf64(step_from=3))
    assert s["steps"], s
    assert "Step between layer 2 and layer 3: jumps up" in body


def test_findings_smooth(tmp_path):
    import numpy as np
    t = [(n, np.ones(a.shape)) for n, a in _hf64()]
    st, body, s = _page(tmp_path, t)
    assert st == 200 and "No ridges found." in body and "No steps found." in body


def test_findings_degenerate(tmp_path):
    import numpy as np
    st, body, s = _page(tmp_path, [("w", np.ones(4))])
    assert st == 200 and s is None and "No findings:" in body


def test_render_findings_unit():
    from model_viz.viewer import render_findings
    out = render_findings({"note": "<b>x</b>", "summary": {
        "median": float("nan"), "roughness": 0.1, "depth_trend": 0.0, "ridges": [], "steps": []}})
    assert "&lt;b&gt;" in out and "<b>" not in out and "n/a" in out
    assert "No ridges found." in out and "No steps found." in out and "flat" in out
    assert "No findings" in render_findings(None)
    out = render_findings({"summary": {"ridges": [{"channels": [40, 56], "height": 0.4}],
                                        "steps": [{"after_layer": 2, "before_layer": 3, "jump": -0.5}]}})
    assert "channels 40 to 56" in out and "layer 2 and layer 3: jumps down" in out
    assert "<section" in render_model("m", [{"name": "a", "dtype": "F32", "shape": [1]}])


def test_render_index_tensor_errors():
    out = render_index([{"id": "a", "tensor_error_count": 2}, {"id": "b", "tensor_error_count": 0}, {"id": "c"}])
    assert '<a href="/view/a">a</a> <span class="tensor-errors">(2 tensor errors)</span>' in out
    assert out.count("tensor error") == 1
    assert "(1 tensor error)" in render_index([{"id": "a", "tensor_error_count": 1}])


def test_view_and_api_tensor_error_count(tmp_path):
    import json
    import threading
    from model_viz.server import make_server
    from tests.test_mxfp8 import _mismatch_file
    from tests.test_server import A, write_st
    write_st(tmp_path / "ok.safetensors", [("a", A)])
    _mismatch_file(tmp_path / "mm.safetensors")
    (tmp_path / "empty.safetensors").write_bytes(b"")
    srv = make_server(tmp_path, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    b = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        ents = {e["id"]: e for e in json.loads(get(b + "/api/models")[1])}
        _, view, _ = get(b + "/view")
        st, one, _ = get(b + "/api/models/mm")
        rows = json.loads(get(b + "/api/models/mm/tensors")[1])
        st_e, _, _ = get(b + "/api/models/empty")
    finally:
        srv.shutdown()
        srv.server_close()
    assert ents["ok"]["tensor_error_count"] == 0
    assert ents["mm"]["tensor_error_count"] >= 1 and "error" not in ents["mm"]
    assert "error" in ents["empty"] and "tensor_error_count" not in ents["empty"]
    assert json.loads(one)["tensor_error_count"] == ents["mm"]["tensor_error_count"]
    assert st_e == 422
    assert ents["mm"]["tensor_count"] == (len(rows["tensors"]) if isinstance(rows, dict) else len(rows))
    assert 'href="/view/mm">mm</a> <span class="tensor-errors">' in view
    assert 'href="/view/ok">ok</a></li>' in view



def _cat(n_layers, n_exp):
    layers = []
    for l in range(n_layers):
        items = [{"kind": "family", "template": f"model.layers.{l}.mlp.experts.{{E}}.{p}.weight", "label": f"experts.{{E}}.{p}",
                  "count": n_exp, "first": 0, "last": n_exp - 1, "dtypes": ["NVFP4"], "shape": [4, 4], "group": "experts"}
                 for p in ("gate_proj", "up_proj", "down_proj")]
        items.append({"kind": "tensor", "name": f"model.layers.{l}.self_attn.q_proj.weight", "label": "self_attn.q_proj.weight",
                      "dtype": "BF16", "shape": [4, 4], "group": "attention"})
        layers.append({"layer": l, "label": f"Layer {l}", "hidden_aux": 0, "items": items})
    return {"model": {"id": "m", "format": "safetensors", "tensor_count": n_layers * (3 * n_exp + 1), "config": None,
                      "describe": {"title": "M <b>", "facts": [["Layers", str(n_layers)]], "what": "w"}},
            "tensor_count": n_layers * (3 * n_exp + 1), "layers": layers}


def test_catalog_embedded_escaped_and_small():
    import json
    import re
    cat = _cat(3, 256)
    cat["layers"][0]["items"][3]["name"] = "evil</script><script>alert(1)</script>"
    rows = [{"name": "x", "dtype": "F32", "shape": [1]}]
    page = render_model("m", rows, catalog=cat)
    assert page.count("</script>") == page.count("<script")
    got = json.loads(re.search(r'<script type="application/json" id="catalog">(.*?)</script>', page, re.S).group(1))
    assert got["layers"][0]["items"][3]["name"].startswith("evil</script>")
    assert "M &lt;b&gt;" in page and "<b>" not in page
    big = render_model("m", rows, catalog=_cat(40, 256))
    assert len(big.encode()) < 100_000
    assert "model.layers.39.self_attn.q_proj.weight" in big


def test_catalog_layer_filter_and_fallback():
    from model_viz.viewer import build_fallback_catalog
    cat = _cat(3, 8)
    page = render_model("m", [{"name": f"model.layers.{i}.self_attn.q_proj.weight", "dtype": "F32", "shape": [2, 2]}
                              for i in range(3)], layer=1, catalog=cat)
    head = page.split("Gallery")[0]
    assert "model.layers.1.self_attn" in head and "model.layers.0.self_attn" not in head
    assert 'data-layer="1"' in page and "Gallery" in page
    rows = [{"name": f"model.layers.{l}.mlp.experts.{e}.down_proj.weight", "dtype": "F32", "shape": [2, 2]}
            for l in range(2) for e in range(256)]
    fb = build_fallback_catalog("m", rows)
    assert [len(ly["items"]) for ly in fb["layers"]] == [1, 1] and fb["layers"][0]["items"][0]["count"] == 256
    small = build_fallback_catalog("m", rows[:3])
    assert [it["kind"] for it in small["layers"][0]["items"]] == ["tensor"] * 3


def test_page_size_70k_tensors():
    rows = [{"name": f"model.layers.{l}.mlp.experts.{e}.{p}.weight", "dtype": "U8", "shape": [4, 4]}
            for l in range(90) for e in range(256) for p in ("gate_proj", "up_proj", "down_proj")][:70_000]
    page = render_model("big", rows)
    assert len(page.encode()) < 400_000 and "render.png" in page


def test_terrain_tooltip_touch_keyboard_hooks():
    import pathlib
    root = pathlib.Path(__file__).parent.parent / "src/model_viz/static"
    js, css = (root / "terrain.js").read_text(), (root / "app.css").read_text()
    for needle in ("terrain-tip", "onTap", "ArrowRight", "Escape", "pointerType", "times this model"):
        assert needle in js, needle
    assert ".terrain-tip" in css and "canvas.terrain-gl:focus-visible" in css


def test_terrain_interaction_in_node():
    """Drive terrain.js with a fake DOM/WebGL: hover tooltip, keyboard, tap, pinch, drag."""
    import pathlib
    import shutil
    import subprocess
    import pytest
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    here = pathlib.Path(__file__).parent
    r = subprocess.run([node, str(here / "js/terrain_interaction.js"),
                        str(here.parent / "src/model_viz/static/terrain.js")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ALL OK" in r.stdout
