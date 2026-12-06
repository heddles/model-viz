"""The calm-instrument design: little visible prose, explanations behind ? and drawers, accessible and self-hosted."""
import json
import re
import threading
from html.parser import HTMLParser

import numpy as np
import pytest

from model_viz.server import make_server
from model_viz.terrain_explain import shape_readout
from tests.test_server import raw, write_st

RNG = np.random.default_rng(5)


class _Visible(HTMLParser):
    """Words a reader sees on first load: skips hidden elements, closed drawers (but not their summary), popovers, scripts."""

    def __init__(self):
        super().__init__()
        self.words, self.stack = [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("br", "img", "input", "meta", "link"):
            return
        skip = (tag in ("script", "style", "noscript", "option", "title") or "hidden" in a
                or "info-pop" in (a.get("class") or "").split())
        self.stack.append((tag, skip, tag == "details" and "open" not in a))

    def handle_endtag(self, tag):
        while self.stack:
            t = self.stack.pop()
            if t[0] == tag:
                break

    def handle_data(self, data):
        hidden = False
        for i, (tag, skip, closed) in enumerate(self.stack):
            if skip:
                hidden = True
            if closed and not any(t == "summary" for t, _, _ in self.stack[i + 1:]):
                hidden = True
        if not hidden:
            self.words += data.split()


def visible_words(page: str) -> int:
    p = _Visible()
    p.feed(page)
    return len(p.words)


@pytest.fixture
def base(tmp_path):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        write_st(tmp_path / d / "model.safetensors", [("model.embed_tokens.weight", RNG.normal(0, .02, (16, 8))),
                 ("model.layers.0.self_attn.q_proj.weight", RNG.normal(0, .02, (8, 8))),
                 ("model.layers.1.self_attn.q_proj.weight", RNG.normal(0, .02, (8, 8)))])
        (tmp_path / d / "config.json").write_text(json.dumps({"name": d.upper() + " model"}))
    srv = make_server(tmp_path, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _get(base, path):
    st, body, hd = raw(base + path)
    assert st == 200, path
    return body.decode(), hd


def test_first_load_prose_budget(base):
    """Before this redesign the stacked page had ~1,600-2,100 visible words. The server-rendered shell must stay small
    (JavaScript adds numbers and chart labels; every explanation is behind a ? or a closed drawer)."""
    page, _ = _get(base, "/view/a")
    n = visible_words(page)
    assert n < 140, n
    cmp_, _ = _get(base, "/compare?a=a&b=b")
    assert visible_words(cmp_) < 140, visible_words(cmp_)


def test_no_explanation_is_open_by_default(base):
    page, _ = _get(base, "/view/a")
    assert "<details" in page and not re.search(r"<details[^>]*\sopen", page)
    for m in re.finditer(r'<button type="button" class="info"[^>]*aria-expanded="([a-z]+)"', page):
        assert m.group(1) == "false"
    assert len(re.findall(r'class="info-pop"[^>]*hidden', page)) >= 6        # popovers exist, closed
    for drawer in ("read-terrain", "ov-stands", "details-drawer"):
        assert f'id="{drawer}"' in page


def test_no_eyebrows_badges_or_dot_soup(base):
    page, _ = _get(base, "/view/a")
    for banned in ("WHOLE MODEL", "SELECTED LAYER", "scope-badge", "ic-n", "icard", "In plain words", "Zoom out", "Zoom in"):
        assert banned not in page, banned
    css = open("src/model_viz/static/design.css").read()
    assert "text-transform: uppercase" not in css
    assert "transition: all" not in css and "transition:all" not in css


def test_view_switch_is_an_accessible_segmented_control(base):
    page, _ = _get(base, "/view/a")
    assert re.search(r'<div class="seg" role="tablist">', page)
    assert page.count('role="tab"') >= 2 and 'aria-selected="true"' in page
    js, _ = _get(base, "/static/scope.js")
    for needle in ("mv-shown", "hashchange", "q.has(\"layer\")", "q.has(\"tensor\")", "#scope-tensor", "aria-selected"):
        assert needle in js, needle
    ui, _ = _get(base, "/static/ui.js")
    assert "Escape" in ui and "aria-expanded" in ui and "closeAll" in ui


def test_design_tokens_and_guidelines(base):
    css, hd = _get(base, "/static/design.css")
    assert hd["Content-Type"].startswith("text/css")
    for needle in ("--ink:", "--surface:", "--line:", "--accent:", "--ok:", "--caution:", "--risk:", "Hanken Grotesk",
                   "font-variant-numeric: tabular-nums", ":focus-visible", "prefers-reduced-motion: reduce", "font-display: swap",
                   "@media (max-width: 960px)"):
        assert needle in css, needle
    # the five-colour palette: only the accent is a UI hue; the verdict colours are used for dots and nothing else
    assert css.count("var(--ok)") <= 3 and css.count("var(--risk)") <= 4


def test_fonts_are_self_hosted_with_their_licence(base):
    for w in ("Regular", "Medium", "SemiBold"):
        st, body, hd = raw(base + f"/static/fonts/HankenGrotesk-{w}.woff2")
        assert st == 200 and hd["Content-Type"] == "font/woff2" and body[:4] == b"wOF2" and 5_000 < len(body) < 60_000
    st, body, _ = raw(base + "/static/fonts/OFL.txt")
    assert st == 200 and b"SIL OPEN FONT LICENSE" in body.upper()
    assert raw(base + "/static/fonts/Other.woff2")[0] == 404 and raw(base + "/static/fonts/../app.css")[0] in (404, 400)
    page, _ = _get(base, "/view/a")
    assert 'rel="preload"' in page and "/static/design.css" in page and "/static/ui.js" in page
    assert "fonts.googleapis" not in page and "http://" not in page and "https://" not in page.replace("https://doi.org", "")


def test_terrain_is_the_hero_and_summary_strip_is_there(base):
    page, _ = _get(base, "/view/a")
    assert page.index('class="hero"') < page.index('id="ov-pills"') < page.index('id="read-terrain"') < page.index('class="chart-grid"')
    assert 'data-dist="1.55"' in page and 'width="1040" height="560"' in page and "data-defer" not in page    # loads at once, large
    assert page.count('class="ov-chart"') == 4


def test_inspector_layout_kpis_plot_minis_details(base):
    page, _ = _get(base, "/view/a")
    order = [page.index(k) for k in ('id="kpi-strip"', 'id="app"', 'id="pill-bar"', 'id="mini-charts"', 'id="details-drawer"')]
    assert order == sorted(order)                                    # indicators, then the plot, pills, three charts, details
    assert 'class="kpis"' in page and page.count('class="skel-tile"') == 0 and page.count("kpi skel-tile") == 4
    assert 'id="panel"' in page and 'class="app"' in page and "pane panel" not in page    # no right-hand text column
    assert re.search(r'id="tab-heat"[^>]*>2D map<', page) and re.search(r'id="tab-3d"[^>]*>3D surface<', page)


def test_shape_readout_carries_the_trend_for_the_summary_pills():
    rng = np.random.default_rng(0)
    h = -1.7 + 0.01 * rng.normal(size=(12, 16))
    h += np.linspace(0, 0.2, 12)[:, None]
    t = {"heights": h.tolist(), "layers": list(range(12)), "hidden": 64, "bins": 16,
         "summary": {"depth_trend": 0.2, "roughness": 0.05, "ridges": [], "steps": []}}
    sh = shape_readout(t)
    assert sh["trend_pct"] == pytest.approx((10 ** 0.2 - 1) * 100) and sh["peak"]["layer"] == 11
    t["summary"]["depth_trend"] = None
    assert shape_readout(t)["trend_pct"] is None


def test_overview_js_has_no_tab_dependencies_left():
    js = open("src/model_viz/static/overview.js").read()
    assert "ov-view-map" not in js and "ov-view-3d" not in js and "started3d" not in js and "data-ovtab" not in js
    assert "renderPills" in js and "No trend with depth" in js
