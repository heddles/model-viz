"""The insight cards: page wiring, assets, guide section and the research notes stay consistent with the code."""
import json
import pathlib
import re
import threading

import numpy as np
import pytest

from model_viz import insights as I
from model_viz.server import make_server
from tests.test_server import raw, write_st

ROOT = pathlib.Path(__file__).parent.parent


@pytest.fixture
def base(tmp_path):
    rng = np.random.default_rng(3)
    write_st(tmp_path / "m.safetensors", [("model.layers.0.mlp.down_proj.weight", rng.normal(0, .02, (64, 128)))])
    srv = make_server(tmp_path, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _static(base, name):
    st, body, _ = raw(base + "/static/" + name)
    assert st == 200, name
    return body.decode()


def test_model_page_loads_insights_after_panel_and_has_pin_toggle(base):
    st, body, _ = raw(base + "/view/m")
    page = body.decode()
    assert st == 200 and '<label class="check" id="pins-wrap" hidden>' in page and 'id="pins-toggle"' in page
    for hook in ('id="kpi-strip"', 'id="mini-spectrum"', 'id="mini-balance"', 'id="mini-hist"', 'id="pill-bar"', 'id="details-drawer"'):
        assert hook in page, hook
    order = [page.index(f"/static/{n}") for n in ("panel.js", "insights.js", "explorer.js")]
    assert order == sorted(order)                                       # card placeholders exist before insights fill them
    assert "/api/models/m/insights" not in page                         # nothing is fetched or computed by the page itself


def test_inspector_readouts_and_the_honest_caveats(base):
    panel, ins = _static(base, "panel.js"), _static(base, "insights.js")
    for needle in ("det-spectral", "det-structure", "det-outliers", "det-method", "Methods and sources"):
        assert needle in panel, needle
    for needle in ("Effective rank", "Spectral α", "Outliers and quantization", "INT4", "not a quality score", "of one family",
                   "Elhage et al. 2021", "Geva et al. 2021", "Yu et al. 2024", "Dettmers et al. 2022", "Weight size is not importance",
                   "heuristic from this tensor alone", "not proof", "Martin &amp; Mahoney"):
        assert needle in ins, needle
    assert "SwiGLU is an analogy" in ins and "SwiGLU adds a gate" in panel          # the analogy is stated, not hidden
    assert "/insights" in ins and 'MV.emit("pins")' in ins
    assert "Large is not the same as important" in panel                             # said once, in the methods drawer


def test_heatmap_draws_pins_at_exact_coordinates(base):
    hm = _static(base, "heatmap.js")
    assert "function drawPins" in hm and "(p.col + .5) / o.C" in hm and "(p.row + .5) / o.R" in hm and 'MV.on("pins"' in hm


def test_guide_has_the_tensor_reading_section_with_citations(base):
    st, body, _ = raw(base + "/guide")
    g = body.decode()
    assert st == 200 and 'id="tensor-insights"' in g
    for needle in ("Martin and Mahoney 2021", "Elhage et al. 2021", "Geva et al. 2021", "Yu et al. 2024", "Dettmers et al. 2022",
                   "docs/weight-insights.md", "large is not the same as important"):
        assert needle in g, needle


def test_research_notes_match_the_code():
    doc = (ROOT / "docs" / "weight-insights.md").read_text()
    assert "64 million" in doc and I.MAX_NUMEL == 64_000_000
    assert "1024" in doc and I.EXACT_DIM == 1024 and "top 128" in doc and I.SKETCH_K == 128
    assert "at least 10 tail points" in doc and I.MIN_TAIL == 10 and "at least 32" in doc and I.MIN_ALPHA_DIM == 32
    for needle in ("5% of the median", "4× the median", "20× the tensor RMS", "8× the RMS", "max|w|/7", "max|w|/127",
                   "under 1.6 low", "under 3.5 moderate", "under 0.15 low", "under 0.5 moderate"):
        assert needle in doc, needle
    for src in ("Martin & Mahoney", "Clauset", "Elhage", "Geva", "Yu, Wang", "Dettmers", "Kovaleva"):
        assert src in doc, src
    assert "not a quality score" in doc and "large is not the same as important" in doc


def test_regime_bands_in_code_match_the_documentation():
    assert I.alpha_regime(1.99)["id"] == "over_concentrated" and I.alpha_regime(2.0)["id"] == "well_correlated"
    assert I.alpha_regime(4.0)["id"] == "well_correlated" and I.alpha_regime(6.0)["id"] == "weakly_correlated"
    assert I.alpha_regime(6.01)["id"] == "under_structured"


def test_insights_json_is_what_the_cards_read(base):
    st, body, _ = raw(base + "/api/models/m/insights?tensor=model.layers.0.mlp.down_proj.weight")
    d = json.loads(body)
    assert st == 200
    sp = d["spectral"]
    for k in ("effective_rank", "stable_rank", "top10_energy", "capacity_used", "above_noise", "noise_edge_sigma", "chart", "method", "dim"):
        assert k in sp, k
    st_ = d["structure"]
    for k in ("neurons", "channels", "top_neurons", "hot_channels", "dead", "neuron_curve", "channel_curve", "top1pct_energy"):
        assert k in st_, k
    q = d["outliers"]["quant"]
    for k in ("max_over_rms", "p999_over_rms", "max_over_p999", "tail_vs_bell", "step4_over_rms", "step8_over_rms", "verdict4", "verdict8", "kurtosis"):
        assert k in q, k
    assert re.fullmatch(r"(low|moderate|high)", q["verdict4"]) and d["outliers"]["spikes"][0].keys() >= {"row", "col", "value", "ratio_rms", "isolated"}
