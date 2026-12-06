import re
from pathlib import Path

from model_viz.explain import FEATURES, GROUND_RULES, LABELS, SOURCES
from model_viz.viewer import render_compare, render_findings, render_guide

REF = (Path(__file__).parents[1] / "goal" / "reference" / "interpretation.md").read_text()
IDS = ["ridges", "norms", "roughness", "depth", "steps", "level", "similar", "quantization", "spectral"]
HEADS = {"ridges": "## Ridges", "norms": "## Norm-gain", "roughness": "## Roughness", "depth": "## Depth trend",
         "steps": "## Steps", "level": "## Level", "similar": "## Similar terrains",
         "quantization": "## Where quantization", "spectral": "## Spectral"}
URLS = set(re.findall(r"https://(?:arxiv\.org/abs/\d{4}\.\d{4,5}|doi\.org/[^\s)]+)", REF))


def ref_section(fid):
    parts = re.split(r"(?m)^(?=## )", REF)
    return next(p for p in parts if p.startswith(HEADS[fid]))


def test_ids_and_order():
    assert list(FEATURES) == IDS


def test_labels_match_reference():
    """Checks only that each label appears in the matching reference section; the reviewer compares claims."""
    for fid in IDS:
        sec, f = ref_section(fid).lower(), FEATURES[fid]
        assert f["label"] in LABELS and f["known_label"] in (*LABELS, None)
        assert f["label"] in sec, fid
        if f["known_label"] not in (None, "not known"):
            assert f["known_label"] in sec, fid
        assert (f["not_mean_label"] == "not known") == (fid in ("roughness", "depth", "steps"))
        if f["not_mean_label"]:
            assert "(not known)" in sec


def test_sources_are_reference_urls():
    for s in SOURCES.values():
        assert s["url"] in URLS
    for f in FEATURES.values():
        assert all(k in SOURCES for k in f["sources"])


def test_one_sentence():
    for f in FEATURES.values():
        m = f["may_mean"]
        assert m.endswith(".") and ". " not in m


def test_no_important():
    texts = list(GROUND_RULES) + [str(v) for f in FEATURES.values() for v in f.values()]
    for t in texts:
        if "important" in t:
            assert "not" in t.lower() or "never" in t.lower()


def test_guide_sections_and_rules():
    g = render_guide()
    for fid in IDS:
        assert f'id="{fid}"' in g
    low = g.lower()
    for w in ("consistent with", "activation", "large", "capability", "10 models", "/api/analysis/correlation",
              "does not mean", "/terrain/cell", "terrain-diff", "/compare", "norm_ridges", ".roles", ".layers"):
        assert w in low, w
    assert sum(u in g for u in URLS) >= 8
    for sec in g.split('<section id="')[2:11]:
        assert any(f'data-label="{l}"' in sec for l in LABELS)
        assert "https://" in sec or "None" in sec


def test_findings_links():
    s = {"median": -1.5, "roughness": 0.2, "depth_trend": 0.3,
         "ridges": [{"channels": [40, 56], "height": 0.4, "bins": [10, 10],
                     "roles": {"ffn_down": 0.7, "attn_q": 0.3}, "layers": [2, 0, 5]}],
         "steps": [{"after_layer": 3, "before_layer": 4, "jump": 0.5}]}
    out = render_findings({"summary": s}, "m")
    for fid in ("ridges", "steps", "level", "roughness", "depth", "norms"):
        assert f"/guide#{fid}" in out
        assert FEATURES[fid]["may_mean"] in out
    assert "ffn_down (70%)" in out and "layers 2, 0, 5" in out
    assert "/api/models/m/terrain/cell?layer=2&amp;bin=10" in out
    assert "/terrain/cell" not in render_findings({"summary": s})


def test_findings_malformed_ridge_evidence():
    for bad in ({"roles": "x", "layers": [True]}, {"roles": {"a": "b"}}, {}):
        r = {"channels": [1, 2], "height": 1, **bad}
        out = render_findings({"summary": {"ridges": [r]}}, "m")
        assert "/guide#ridges" in out and "/terrain/cell" not in out and "mostly" not in out


def test_findings_norm_ridges():
    out = render_findings({"summary": {"norm_ridges": [{"channels": [3, 9]}]}})
    assert "Norm ridge: channels 3 to 9" in out and "/guide#norms" in out


def test_compare_findings():
    c = render_compare("a", "b")
    for fid in ("level", "quantization", "norms", "similar"):
        assert f"/guide#{fid}" in c and FEATURES[fid]["may_mean"] in c
    assert 'class="info"' in c and 'id="info-the-difference-map"' in c        # the explanation is a closed popover now


def test_norm_band_check_link_is_contract_anchor():
    g = render_guide()
    assert 'href="/view#norm-band"' in g
    assert "/api/models/&lt;id&gt;/terrain" in g
