"""Whole-model vs selected-tensor scopes, and the self-explaining terrain and tensor views."""
import html
import json
import re
import threading
import urllib.parse

import numpy as np
import pytest

from model_viz import roles
from model_viz.explain import FEATURES, LABELS, NK
from model_viz.names import config_name  # noqa: F401  (names are exercised via the pages below)
from model_viz.server import make_server
from model_viz.tensor_inspect import inspect_tensor
from model_viz.terrain_explain import explain_terrain, shape_readout
from model_viz.viewer import render_compare, render_model
from tests.test_server import raw, write_st

LAYERS = [("model.embed_tokens.weight", np.arange(8 * 4, dtype=float).reshape(8, 4) / 10)] + [
    (f"model.layers.{i}.{n}.weight", np.ones((4, 4)) * (1 + i)) for i in range(3) for n in ("self_attn.q_proj", "mlp.down_proj")]


def _terrain(L=12, B=16, ridge=True, trend=0.0, hidden=64):
    rng = np.random.default_rng(0)
    h = -1.7 + 0.01 * rng.normal(size=(L, B))
    summary = {"depth_trend": trend, "roughness": 0.1, "ridges": [], "steps": []}
    if ridge:
        h[:, 5:7] += 0.4
        summary["ridges"] = [{"bins": [5, 6], "channels": [20, 28], "height": 0.4}]
    return {"heights": h.tolist(), "layers": list(range(L)), "hidden": hidden, "bins": B, "summary": summary}


def _lines(t):
    return {ln["kind"]: ln for ln in shape_readout(t)["lines"]}


# ---- shape readout (server, measured) ---------------------------------------------------------------------------

def test_shape_readout_ridge_is_measured_and_carries_the_reference_label():
    ln = _lines(_terrain())["ridge"]
    assert "Channels 20–27" in ln["text"] and "in 12 of 12 layers" in ln["text"] and "2.5x" in ln["text"]
    assert ln["may_mean"] == FEATURES["ridges"]["may_mean"] and ln["label"] == FEATURES["ridges"]["label"]


def test_shape_readout_without_a_ridge_says_so():
    ln = _lines(_terrain(ridge=False))["ridge"]
    assert "No band of channels stands out" in ln["text"] and ln["label"] in LABELS


def test_shape_readout_measurements_have_no_claim():
    for kind in ("peak",):
        ln = _lines(_terrain())[kind]
        assert ln["may_mean"] == "" and ln["label"] == ""      # a measurement, not an interpretation
    assert all(ln["label"] in LABELS + ("",) for ln in shape_readout(_terrain())["lines"])


def test_shape_readout_depth_thirds_signs_and_meaning():
    t = _terrain(ridge=False)
    h = np.asarray(t["heights"])
    h[8:, :] += 0.1                                            # late third larger
    t["heights"] = h.tolist()
    d = _lines(t)["depth_thirds"]
    assert "late layers (layers 8–11) have the largest weights (+" in d["text"] and "smallest (" in d["text"]
    assert d["may_mean"] == FEATURES["depth"]["may_mean"]       # the residual-stream reading fits a larger late third
    h[8:, :] -= 0.1
    h[:4, :] += 0.1                                            # now the early third is larger
    t["heights"] = h.tolist()
    d = _lines(t)["depth_thirds"]
    assert "early layers (layers 0–3) have the largest weights" in d["text"]
    assert d["may_mean"] == ""                                 # that reading does not apply, so it is not attached
    assert re.search(r"smallest \(-\d", d["text"]) or "smallest (+" in d["text"]   # signed, never a bare percentage


def test_shape_readout_flat_and_short_models():
    t = _terrain(ridge=False)
    d = _lines(t)["depth_thirds"]
    assert "almost the same through the depth" in d["text"] or "largest weights" in d["text"]
    short = shape_readout(_terrain(L=4))
    assert "depth_thirds" not in {ln["kind"] for ln in short["lines"]}       # fewer than 6 layers: no thirds
    assert shape_readout({"heights": [], "layers": []}) is None


def test_shape_readout_single_channel_wording_and_peak():
    t = _terrain(ridge=False, hidden=16, B=16)
    ln = _lines(t)["peak"]
    assert re.search(r"layer \d+, channel \d+: ", ln["text"]) and "–" not in ln["text"].split(":")[0]
    peak = shape_readout(t)["peak"]
    assert peak["times_median"] >= 1.0 and 0 <= peak["channels"][0] <= peak["channels"][1] < 16


def test_explain_terrain_includes_shape_and_survives_no_terrain():
    out = explain_terrain(_terrain(), None, [], None)
    assert out["shape"]["lines"] and out["shape"]["ridges"][0]["layers_present"] == 12
    assert explain_terrain({"heights": [], "layers": []}, None, [], None)["shape"] is None


# ---- tensor reading (server, measured) --------------------------------------------------------------------------

def _inspect(w, name="model.layers.3.self_attn.q_proj.weight"):
    w = np.asarray(w, "float32")
    res = inspect_tensor(w.shape, w.reshape(-1))
    res["shape"] = list(w.shape)
    role = roles.describe_tensor(name, list(w.shape), "F32", None)
    return res, role


def test_tensor_reading_stripes_and_axes():
    rng = np.random.default_rng(0)
    w = rng.normal(0, .02, (64, 64))
    w[:, 20] *= 12
    w[5, 7] = 1.0
    res, role = _inspect(w)
    r = roles.tensor_reading(res, role, "q")
    assert r["headline"].startswith("Stripes")
    assert any("column 20" in p and "vertical stripe" in p for p in r["points"])
    assert r["axes"]["x"].startswith("Columns (X axis): ") and r["axes"]["y"].startswith("Rows (Y axis): ")
    assert "orange above zero, blue below" in r["axes"]["z"] and "never rescaled per tensor" in r["axes"]["z"]
    assert all(row["label"] in LABELS + ("",) for row in r["legend"]) and len(r["legend"]) >= 5
    assert r["if_changed"]["unknown_label"] == NK and r["if_changed"]["known"] == FEATURES["similar"]["known"]


def test_tensor_reading_even_and_one_d_and_garbage():
    res, role = _inspect(np.random.default_rng(1).normal(0, .02, (64, 64)))
    assert "even surface" in roles.tensor_reading(res, role)["headline"] or "Stripes" in roles.tensor_reading(res, role)["headline"]
    res, role = _inspect(np.linspace(0.9, 1.1, 32), "model.layers.0.input_layernorm.weight")
    r = roles.tensor_reading(res, role)
    assert "single line" in r["headline"] and any("One value per channel" in p for p in r["points"])
    assert roles.tensor_reading(None, None)["legend"]            # never raises
    assert roles.tensor_reading({"stats": {"rms": "x"}, "patterns": [None]}, {})["points"] == []


def test_tensor_reading_plurals():
    w = np.random.default_rng(2).normal(0, .02, (64, 64))
    w[:, 20] *= 15
    res, role = _inspect(w)
    pts = " ".join(roles.tensor_reading(res, role)["points"])
    assert "1 input channel (column) is far larger" in pts or "input channels (columns) are far larger" in pts


# ---- pages ------------------------------------------------------------------------------------------------------

@pytest.fixture
def served(tmp_path):
    for d, name in (("alpha", "Alpha 3B"), ("beta", "Beta <b>3B</b>")):
        (tmp_path / d).mkdir()
        write_st(tmp_path / d / "model.safetensors", LAYERS)
        (tmp_path / d / "config.json").write_text(json.dumps({"name": name}))
    srv = make_server(tmp_path, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _page(base, path):
    st, body, _ = raw(base + path)
    assert st == 200, path
    return body.decode()


def test_model_page_has_two_views_whole_model_first(served):
    page = _page(served, "/view/alpha")
    m, t = page.index('id="scope-model"'), page.index('id="scope-tensor"')
    assert m < t                                                   # zoom out first, then zoom in
    assert 'class="scope-bar"' in page and ">Whole model<" in page and "Layer inspector" in page and 'role="tablist"' in page
    assert 'href="#scope-model"' in page and 'href="#scope-tensor"' in page and 'id="scope-now"' in page
    assert 'data-views="switch"' in page and re.search(r'<section id="scope-tensor"[^>]*\shidden', page)   # one view at a time
    assert 'id="inspect-banner"' in page and 'id="kpi-strip"' in page and 'id="ib-title"' in page
    assert page.index('id="overview"') < t < page.index('id="app"')   # the overview is inside the model view, the explorer in the other
    assert "/static/scope.js" in page and raw(served + "/static/scope.js")[0] == 200
    assert "WHOLE MODEL" not in page and "SELECTED LAYER" not in page and "Zoom out" not in page   # no band badges or headings


def test_layer_page_header_and_way_back(served):
    page = _page(served, "/view/alpha?layer=1")
    assert ">Layer 1<" in page and "Layer 1: choose one of its tensors" in page
    assert 'href="/view/alpha#scope-tensor"' in page and "Show all layers" in page


def test_every_chart_has_a_title_one_line_and_a_closed_popover(served):
    page = _page(served, "/view/alpha")
    for cid in ("ov-profile", "ov-strip", "ov-norms", "ov-map"):
        sect = re.search(rf'<section class="ov-chart" id="{cid}".*?</section>', page, re.S).group(0)
        assert '<p class="sub">' in sect and 'class="info"' in sect and "<h3>" in sect, cid
        pop = re.search(r'<span class="info-pop"[^>]*hidden>(.*?)</span></span>', sect, re.S).group(1)
        assert "What it shows:" in pop and "Look for:" in pop, cid          # the explanation exists, behind the ?
    assert "layer 0, the input end, at the top" in page                    # matches overview.js drawMap
    assert 'aria-expanded="false"' in page and page.count('class="info-pop"') >= 6


def test_terrain_guide_is_reference_backed_and_truthful(served):
    page = _page(served, "/view/alpha")
    g = re.search(r'<aside class="terrain-guide".*?</aside>', page, re.S).group(0)
    assert "Left to right: hidden channel" in g and "Front to back: layer depth" in g and "Height: weight size" in g
    assert "log10 of the RMS" in g and "one decade up is 10 times larger weights" in g      # matches terrain.py / terrain.js
    for fid in ("ridges", "depth", "steps", "roughness"):
        assert html.escape(FEATURES[fid]["may_mean"]) in g and f'/guide#{fid}' in g
    assert 'id="ov-shape"' in g and 'id="ov-axes"' in page
    # changing the model: only what the reference supports, the rest labelled "not known"
    assert html.escape(FEATURES["similar"]["known"]) in g
    assert "makes no claim about how these reshape ridges or valleys" in g and g.count("not known") >= 1
    low = g.lower()
    assert "flatten" not in low and "collapse" not in low and "reasoning layers" not in low and "prune" not in low


def test_compare_pills_only_for_other_models(served):
    page = _page(served, "/view/alpha")
    strip = re.search(r'<div class="strip" id="ov-pills".*?</div>', page, re.S).group(0)
    assert 'href="/compare?a=alpha&amp;b=beta"' in strip and "b=alpha" not in strip
    one = render_model("solo", [{"name": "a", "dtype": "F32", "shape": [1]}], choices=[("solo", "Solo")])
    assert "/compare?a=solo" not in one


def test_hostile_names_are_escaped_in_scope_markup(served):
    for path in ("/view/beta", "/compare?a=alpha&b=beta", "/view"):
        page = _page(served, path)
        assert "Beta <b>3B</b>" not in page and "Beta &lt;b&gt;3B&lt;/b&gt;" in page, path


def test_compare_keeps_both_sections_axes_and_drill_down(served):
    page = _page(served, "/compare?a=alpha&b=beta")
    assert page.index('id="scope-model"') < page.index('id="scope-tensor"') and 'data-views="stack"' in page
    assert "Open a layer" in page and 'id="compare-drill"' in page and 'data-a="alpha"' in page and 'data-b="beta"' in page
    assert page.count("data-axes") == 2 and 'id="cmp-axes"' in page and page.count('data-theme="dark"') == 2
    assert "Left to right: hidden channel" in page and "/static/scope.js" in page      # inside the closed "Read these terrains" drawer
    assert "{html" not in page and "{inspector" not in page          # no unformatted f-string left in the markup
    assert page.index("Alpha 3B") < page.index("Beta") and "WHOLE MODEL" not in page


def test_compare_render_without_choices_still_works():
    page = render_compare("a", "b")
    assert 'id="scope-model"' in page and "against" in page and "compare-pick" not in page


def test_inspect_and_explain_endpoints_carry_the_new_fields(served):
    q = urllib.parse.quote("model.layers.0.self_attn.q_proj.weight")
    st, body, _ = raw(served + f"/api/models/alpha/inspect?tensor={q}")
    d = json.loads(body)
    assert st == 200 and d["reading"]["axes"]["x"] and d["reading"]["headline"] and d["reading"]["points"] is not None
    st, body, _ = raw(served + "/api/models/alpha/terrain/explain")
    d = json.loads(body)
    assert st == 200 and d["shape"]["lines"]


def test_static_assets_match_the_markup(served):
    def js(name):
        st, body, _ = raw(served + "/static/" + name)
        assert st == 200
        return body.decode()
    t = js("terrain.js")
    for needle in ("hidden channel", "layer depth", "up = 10\\u00d7 larger weights", "shared frame RMS", "(input)", "(output)"):
        assert needle in t, needle
    v = js("viewer.js")
    assert "gl.POINTS" not in v and "drawElements" in v and "zero plane" in v and "weight value (block average)" in v
    p = js("panel.js")
    assert "Reading the picture" in p and "If it had been trained differently" in p
    sc = js("scope.js")
    assert "self-attention" in sc and "mv-diff" in sc and "mv-shown" in sc
    ex = js("explorer.js")
    assert ".scrollIntoView(" not in ex and "preventScroll" in ex          # selecting a tensor must not scroll the page
    assert "tensor=" in js("switcher.js")                               # switching models keeps the tensor


def test_3d_tensor_view_offers_a_metric_and_is_a_mesh(served):
    page = _page(served, "/view/alpha")
    assert 'id="gl-metric"' in page and "Height shows" in page and 'id="gl-guide"' in page and 'id="gl-legend"' in page
    sel = re.search(r'<select id="gl-metric">(.*?)</select>', page, re.S).group(1)
    assert sel.index('value="rms" selected') < sel.index('value="mean"')   # size (RMS) first: stripes and outliers stay visible
    st, body, _ = raw(served + "/static/viewer.js")
    v = body.decode()
    for needle in ("gl.TRIANGLES", "ELEMENT_ARRAY_BUFFER", "METRIC_WORDS", "zero plane", "maxabs", "never rescaled"):
        assert needle in v, needle
