"""Server-rendered HTML pages (one local script, no external resources)."""

from __future__ import annotations

import html
import math
from urllib.parse import quote

from model_viz.explain import FEATURES, GROUND_RULES, LABEL_DEFS, LABELS, SOURCES
from model_viz.fingerprint import classify
from model_viz.guide import EXAMPLES


_CSS = (
    "body{font:16px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#222;background:#fafafa}"
    "a{color:#0645ad}ul{padding-left:1.5rem}li{margin:.25rem 0}.unreadable{color:#a00}"
    "section.tensor{border:1px solid #ccc;border-radius:6px;background:#fff;padding:1rem;margin:1rem 0}"
    "section.tensor h2{font:600 1.1rem monospace;margin:0 0 .5rem;word-break:break-all}"
    "table{border-collapse:collapse;font-size:.9rem}"
    "th,td{border:1px solid #ddd;padding:.2rem .5rem;text-align:right}"
    "td:first-child,th:first-child{text-align:left}"
    "section.tensor img{display:block;margin-top:.75rem;width:384px;max-width:100%;height:auto;"
    "image-rendering:crisp-edges;image-rendering:pixelated}"
    "details.layer-group{margin:1rem 0}details.layer-group>summary{cursor:pointer;font-weight:600}"
    "canvas.terrain-gl{display:block;max-width:100%;background:#fff;border:1px solid #ddd;border-radius:6px;touch-action:none;cursor:grab}"
    "nav{margin-bottom:1rem}"
    ".confidence{font-size:.8rem;border:1px solid #888;border-radius:4px;padding:0 .3rem}"
    ".confidence[data-label='well established']{background:#dff0d8}"
    ".confidence[data-label='plausible']{background:#fcf8e3}"
    ".confidence[data-label='not known']{background:#eee}"
    ".compare{display:flex;gap:1rem;flex-wrap:wrap}"
    "canvas#gl{display:block;max-width:100%;background:#10131a;border-radius:6px;touch-action:none;cursor:grab}"
)


def _head(title: str) -> str:
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{html.escape(title)}</title>\n<style>{_CSS}</style>\n</head>\n<body>\n"
        '<nav><a href="/guide">Guide</a></nav>\n'
    )


def _terrain_canvas(model_id: str, canvas_id: str, label: str, group: str = "") -> str:
    e = html.escape
    url = "/api/models/" + quote(model_id, safe="") + "/terrain"
    status_url = url + "/status"
    grp = f' data-group="{e(group, quote=True)}"' if group else ""
    return (
        f'<figure><canvas class="terrain-gl" id="{e(canvas_id, quote=True)}" width="720" height="480" '
        f'data-terrain-url="{e(url, quote=True)}" data-status-url="{e(status_url, quote=True)}" data-model="{e(model_id, quote=True)}"{grp} '
        f'aria-label="{e("Terrain of " + label, quote=True)}"></canvas>\n'
        f'<figcaption>{e(label)} <span class="terrain-status" role="status">Loading terrain...</span></figcaption></figure>'
    )


def _explain_p(fid: str, cls: str) -> str:
    f = FEATURES[fid]
    return (f'<p class="{cls}"><span class="may-mean">{html.escape(f["may_mean"])}</span> '
            f'{_label(f["label"])} <a href="/guide#{fid}">What this means</a></p>\n')


def render_compare(a_id: str, b_id: str) -> str:
    e = html.escape
    body = (
        f"<h1>Compare {e(a_id)} vs {e(b_id)}</h1>\n"
        '<p><a href="/view">Back to models</a></p>\n'
        '<div class="compare">\n'
        + _terrain_canvas(a_id, "terrain-a", a_id, "cmp") + "\n"
        + _terrain_canvas(b_id, "terrain-b", b_id, "cmp")
        + "\n</div>\n"
        + '<section id="terrain-diff" data-diff-url="'
        + e("/api/analysis/terrain-diff?a=" + quote(a_id, safe="") + "&b=" + quote(b_id, safe=""), quote=True)
        + '">\n<h2>Where they differ</h2>\n'
        + _explain_p("quantization", "diff-explain") +
        '<p class="diff-status" role="status">Loading difference...</p>\n'
        '<div class="diff-map"></div>\n<p class="diff-summary"></p>\n<ol class="diff-top"></ol>\n</section>\n'
        "<p>Shared absolute height axis: both terrains use the same offset and scale, "
        "so a model with larger RMS sits higher.</p>\n"
        '<section id="compare-findings" class="findings">\n<h2>What the differences may mean</h2>\n<ul>\n'
        + "\n".join(_finding(t, f) for t, f in (
            ("Level: how high one model stands above the other.", "level"),
            ("Quantization change: the cells that differ in the difference map.", "quantization"),
            ("Norm band: the shaded band of per-layer norms in each terrain.", "norms"),
            ("Similar terrains: a small distance between the two.", "similar")))
        + "\n</ul>\n</section>\n"
        '<noscript>Enable JavaScript for the terrains.</noscript>\n'
        '<script src="/static/terrain.js" defer></script>'
    )
    return _page(f"Compare {a_id} vs {b_id} - model-viz", body)


def _item(e: dict) -> str:
    i = e["id"]
    if e.get("error") is not None:
        return f'<li>{html.escape(i)} <span class="unreadable">(unreadable: {html.escape(str(e["error"]))})</span></li>'
    n = e.get("tensor_error_count") or 0
    extra = f' <span class="tensor-errors">({n} tensor error{"s" if n != 1 else ""})</span>' if n > 0 else ""
    return f'<li><a href="/view/{quote(i, safe="")}">{html.escape(i)}</a>{extra}</li>'


def render_index(entries: list[dict]) -> str:
    """Render the index page; entries are dicts with "id" and optional "error".

    Errored entries are shown as non-link text marked unreadable.
    """
    if entries:
        body = "<ul>\n" + "\n".join(_item(e) for e in entries) + "\n</ul>"
    else:
        body = "<p>No models found.</p>"
    ok = [e["id"] for e in entries if e.get("error") is None]
    if len(ok) >= 2:
        opt = lambda sel: "".join(  # noqa: E731
            f'<option value="{html.escape(i, quote=True)}"{" selected" if i == sel else ""}>{html.escape(i)}</option>'
            for i in ok
        )
        body += (
            '\n<h2>Compare</h2>\n<form action="/compare" method="get">\n'
            f'<label>A <select name="a">{opt(ok[0])}</select></label>\n'
            f'<label>B <select name="b">{opt(ok[1])}</select></label>\n'
            '<button type="submit">Compare</button>\n</form>\n'
            f'<p><a href="/compare?a={quote(ok[0], safe="")}&amp;b={quote(ok[1], safe="")}">'
            f"Compare {html.escape(ok[0])} and {html.escape(ok[1])}</a></p>"
        )
    return (
        _head("model-viz")
        + "<h1>model-viz</h1>\n"
        "<p>This page lists the models served by this instance, as reported by "
        "/api/models. Follow a link to see the tensors of a model.</p>\n"
        f"{body}\n</body>\n</html>\n"
    )


def _page(title: str, body: str) -> str:
    return _head(title) + f"{body}\n</body>\n</html>\n"


def render_error_page(title: str, detail: str) -> str:
    return _page(
        title,
        f"<h1>{html.escape(title)}</h1>\n<p>{html.escape(detail)}</p>\n"
        '<p><a href="/view">Back to models</a></p>',
    )


def _fmt(x: object) -> str:
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x):
        return "n/a"
    return f"{x:.6g}"


def _int(x: object) -> str:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return "?"
    return str(int(x))


def _num(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _overlap(a, b) -> bool:
    """Do channel ranges [lo, hi) a and b overlap?"""
    try:
        return a[0] < b[1] and b[0] < a[1]
    except (TypeError, IndexError, KeyError):
        return False


def _label(label: str) -> str:
    return f'<span class="confidence" data-label="{html.escape(label, quote=True)}">{html.escape(label)}</span>'


def _finding(text: str, fid: str, extra: str = "") -> str:
    """One finding: its text, the may-mean sentence, the confidence label and a guide link."""
    f = FEATURES[fid]
    return (f"<li>{html.escape(text)} <span class=\"may-mean\">{html.escape(f['may_mean'])}</span> "
            f"{_label(f['label'])} <a href=\"/guide#{fid}\">What this means</a>{extra}</li>")


def _top_role(r: dict) -> str:
    roles = r.get("roles")
    if not isinstance(roles, dict) or not roles or not all(isinstance(k, str) and _num(v) for k, v in roles.items()):
        return ""
    k, v = max(roles.items(), key=lambda kv: kv[1])
    return f"mostly {k} ({round(v * 100)}%)"


def _layers_of(r: dict) -> list[int]:
    ly = r.get("layers")
    if isinstance(ly, list) and ly and all(isinstance(x, int) and not isinstance(x, bool) for x in ly):
        return ly
    return []


def render_findings(terrain: object, model_id: str | None = None) -> str:
    """Plain-text terrain findings, rendered server-side (no JS needed)."""
    e = html.escape
    t = terrain if isinstance(terrain, dict) else {}
    note = t.get("note")
    note = note if isinstance(note, str) and note else ""
    s = t.get("summary")
    head = '<section class="findings">\n<h2>Findings</h2>\n'
    if not isinstance(s, dict):
        why = note or "the terrain could not be summarised for this model."
        return head + f"<p>No findings: {e(why)}</p>\n</section>"
    items: list[tuple[str, str | None, str]] = [
        (f"Level (median height, log10 RMS): {_fmt(s.get('median'))}", "level", ""),
        (f"Roughness: {_fmt(s.get('roughness'))}", "roughness", "")]
    tr = s.get("depth_trend")
    word = "n/a"
    if _num(tr):
        word = "flat" if abs(tr) < 1e-9 else ("rising" if tr > 0 else "falling")
    items.append((f"Depth trend: {_fmt(tr)} per full depth ({word})", "depth", ""))
    rl = s.get("ridges")
    ridges = [r for r in rl if isinstance(r, dict)] if isinstance(rl, list) else []
    if ridges:
        items.append((f"{_plural(len(ridges), 'ridge')} found.", None, ""))
        for r in ridges:
            ch = r.get("channels")
            ch = ch if isinstance(ch, (list, tuple)) and len(ch) >= 2 else (None, None)
            text = f"Ridge: channels {_int(ch[0])} to {_int(ch[1])}, height {_fmt(r.get('height'))}"
            role, layers = _top_role(r), _layers_of(r)
            if role:
                text += f", {role}"
            if layers:
                text += ", layers " + ", ".join(str(x) for x in layers)
            extra = ""
            bins = r.get("bins")
            b0 = bins[0] if isinstance(bins, (list, tuple)) and bins else None
            if model_id and layers and isinstance(b0, int) and not isinstance(b0, bool):
                href = f"/api/models/{quote(model_id, safe='')}/terrain/cell?layer={int(layers[0])}&bin={int(b0)}"
                extra = f' <a href="{html.escape(href, quote=True)}">cell breakdown</a>'
            items.append((text, "ridges", extra))
    else:
        items.append(("No ridges found.", None, ""))
    nl = s.get("norm_ridges")
    nridges = [r for r in nl if isinstance(r, dict)] if isinstance(nl, list) else []
    nrows = t.get("norms")
    has_norms = isinstance(nrows, list) and any(r is not None for r in nrows)
    if nridges:
        items.append((f"{_plural(len(nridges), 'norm ridge')} found.", None, ""))
        wch = [r.get("channels") for r in ridges]
        for r in nridges:
            ch = r.get("channels")
            ch = ch if isinstance(ch, (list, tuple)) and len(ch) >= 2 else (None, None)
            line = f"Norm ridge: channels {_int(ch[0])} to {_int(ch[1])}, height {_fmt(r.get('height'))}"
            hit = next((w for w in wch if isinstance(w, (list, tuple)) and len(w) >= 2 and _overlap(ch, w)), None)
            if hit is not None:
                line += f" \u2014 same channels as the weight ridge at channels {_int(hit[0])} to {_int(hit[1])}"
            items.append((line, "norms", ""))
    elif has_norms:
        items.append(("No norm ridges found.", None, ""))
    else:
        items.append(("No norm gains found.", None, ""))
    sl = s.get("steps")
    steps = [r for r in sl if isinstance(r, dict)] if isinstance(sl, list) else []
    if steps:
        items.append((f"{_plural(len(steps), 'step')} found.", None, ""))
        for st in steps:
            j = st.get("jump")
            d = "up" if _num(j) and j > 0 else "down"
            al = st.get("after_layer")
            extra = ""
            if model_id and _num(al):
                extra = f' <a href="/view/{quote(model_id, safe="")}?layer={int(al)}">open layer</a>'
            items.append((f"Step between layer {_int(al)} and layer "
                          f"{_int(st.get('before_layer'))}: jumps {d} by {_fmt(abs(j) if _num(j) else None)}",
                          "steps", extra))
    else:
        items.append(("No steps found.", None, ""))
    lis = [_finding(t, f, x) if f else f"<li>{e(t)}</li>" for t, f, x in items]
    nf = FEATURES["norms"]
    lis.append(f"<li>Norm-gain band: <span class=\"may-mean\">{e(nf['may_mean'])}</span> "
               f"{_label(nf['label'])} <a href=\"/guide#norms\">What this means</a></li>")
    out = head + "<ul>\n" + "\n".join(lis) + "\n</ul>"
    if note:
        out += f'\n<p class="note">{e(note)}</p>'
    return out + "\n</section>"


def render_model(model_id: str, rows: list[dict], layer: int | None = None, terrain: dict | None = None) -> str:
    """Render the page for one model: stats and a rendered image per tensor."""
    e = html.escape
    if layer is not None:
        rows = [r for r in rows if classify(str(r.get("name", "")))[0] == layer]
        parts = [
            f"<h1>{e(model_id)} \u2013 Layer {int(layer)}</h1>",
            f'<p><a href="/view/{quote(model_id, safe="")}">All layers</a></p>',
            '<p><a href="/view">Back to models</a></p>',
        ]
    else:
        parts = [f"<h1>{e(model_id)}</h1>", '<p><a href="/view">Back to models</a></p>']
    if not rows:
        parts.append("<p>No tensors.</p>")
    if rows:
        opts = "\n".join(
            f'<option value="{e(str(r.get("name", "")), quote=True)}">{e(str(r.get("name", "")))}</option>'
            for r in rows
        )
        parts.append(
            '<section class="viewer3d">\n<h2>3D view</h2>\n'
            f'<label>Tensor <select id="tensor-select">\n{opts}\n</select></label>\n'
            f'<canvas id="gl" width="720" height="480" data-model="{e(quote(model_id, safe=""), quote=True)}" '
            'aria-label="3D view of the selected tensor"></canvas>\n'
            '<p id="gl-status" role="status">Drag to rotate.</p>\n'
            "<noscript>Enable JavaScript for the 3D view; the images below still work.</noscript>\n"
            '</section>\n<script src="/static/viewer.js" defer></script>'
        )
    parts.append(
        '<section class="terrain">\n<h2>Terrain</h2>\n'
        + _terrain_canvas(model_id, "terrain", model_id)
        + "\n<noscript>Enable JavaScript for the terrain; the rest of the page still works.</noscript>\n"
        '<script src="/static/terrain.js" defer></script>\n</section>'
    )
    if rows:
        parts.append(render_findings(terrain, model_id))
    cols = ("mean", "std", "l2_norm", "zero_fraction", "nonfinite_count")
    head = "".join(f"<th>{c}</th>" for c in ("name", "dtype", "shape") + cols)
    groups: dict[object, list[str]] = {}
    for r in rows:
        name = str(r.get("name", ""))
        shape = r.get("shape") or []
        shape_s = "×".join(str(d) for d in shape) if shape else "scalar"
        src = f"/api/models/{quote(model_id, safe='')}/render.png?tensor={quote(name, safe='')}"
        cells = [e(name), e(str(r.get("dtype", ""))), e(shape_s)]
        stat_cells = "".join(f'<td data-stat="{c}">…</td>' for c in cols)
        layer = classify(name)[0]
        groups.setdefault(layer, []).append(
            f'<section class="tensor">\n<h2>{e(name)}</h2>\n<table data-stats-for="{e(name, quote=True)}">\n<tr>{head}</tr>\n'
            f"<tr>{''.join(f'<td>{c}</td>' for c in cells)}{stat_cells}</tr>\n</table>\n"
            f'<img data-src="{src}" alt="{e(name)}" loading="lazy">\n</section>'
        )
    if rows:
        parts.append('<p id="stats-status" role="status">Loading statistics…</p>')
    order = sorted((k for k in groups if k is not None)) + ([None] if None in groups else [])
    for k in order:
        label = "Other tensors" if k is None else f"Layer {k}"
        n = len(groups[k])
        parts.append(
            f'<details class="layer-group" data-layer="{"other" if k is None else k}">\n'
            f"<summary>{label} ({n} tensor{'s' if n != 1 else ''})</summary>\n"
            + "\n".join(groups[k]) + "\n</details>"
        )
    if rows:
        parts.append('<script src="/static/model.js" defer></script>')
    return _page(f"{model_id} - model-viz", "\n".join(parts))


_CAPTIONS = {
    "smooth": "Smooth: no ridge or step. Every layer and channel sits near the same height.",
    "ridge": "One ridge: a narrow band of channels is higher than its neighbours in every layer.",
    "step": "A step: the height jumps between two layers and stays there.",
}


def _guide_section(fid: str) -> str:
    e = html.escape
    f = FEATURES[fid]
    nm = f["not_mean_label"]
    check = "".join(f'<li><a href="{e(h, quote=True)}">{e(t)}</a></li>' for t, h in f["check"])
    src = "".join(f'<li><a href="{e(SOURCES[k]["url"], quote=True)}">{e(SOURCES[k]["text"])}</a></li>'
                  for k in f["sources"])
    check_extra = f" {e(f['check_text'])}" if f.get("check_text") else ""
    return (
        f'<section id="{fid}" class="feature">\n<h2>{e(f["title"])}</h2>\n'
        f'<h3>What you see</h3>\n<p>{e(f["see"])}</p>\n'
        f'<h3>What is known</h3>\n<p>{e(f["known"])}{" " + _label(f["known_label"]) if f["known_label"] else ""}</p>\n'
        f'<h3>What it may mean</h3>\n<p>{e(f["may_mean"])} {_label(f["label"])}</p>\n'
        f'<h3>What it does not mean</h3>\n<p>{e(f["not_mean"])}{" " + _label(nm) if nm else ""}</p>\n'
        f'<h3>How to check it here</h3>\n<ul>{check}</ul>\n<p>{check_extra.strip()}</p>\n'
        f'<h3>Sources</h3>\n<ul>{src or "<li>None: the reference cites no paper for this.</li>"}</ul>\n</section>\n'
    )


def render_guide() -> str:
    e = html.escape
    figs = "\n".join(
        f'<figure><canvas class="terrain-gl" id="example-{n}" width="720" height="480" '
        f'data-terrain-url="/guide/examples/{n}.json" aria-label="Example terrain: {n}"></canvas>\n'
        f'<figcaption>{e(_CAPTIONS[n])} <span class="terrain-status" role="status">Loading terrain...</span>'
        "</figcaption></figure>"
        for n in EXAMPLES
    )
    body = (
        "<h1>Guide</h1>\n"
        "<section><h2>How a file becomes the terrain</h2>\n"
        "<p>Each tensor is read from the safetensors or GGUF file one at a time. Quantized weights "
        "(GGUF Q8_0/Q4_0, FP8) are dequantized first. Weights are grouped by layer (rows) and by "
        "hidden channel bin (columns). The height of a cell is the log10 of the RMS of the weights in it.</p></section>\n"
        "<section><h2>What to look for</h2>\n"
        "<p>Ridges: a band of channels that is high in all layers. Roughness: how far cells spread "
        "around each layer's median. Slopes and steps: the level changing gradually with depth, or "
        "jumping suddenly between two layers. Level: the overall height, which is the typical weight size.</p></section>\n"
        "<section><h2>What it is for</h2>\n"
        "<p>The purpose is comparing models and spotting structure at a glance, for example whether "
        "quantized copies keep their terrain. Use /compare to put two models side by side.</p></section>\n"
        "<section><h2>What it does not say</h2>\n"
        "<p>The terrain is not a measure of capability or accuracy. "
        "Whether shape predicts ability is an open question, unreliable below 10 models.</p></section>\n"
        '<section id="ground-rules"><h2>Ground rules</h2>\n<ol>\n'
        + "".join(f"<li>{e(r)}</li>\n" for r in GROUND_RULES)
        + "</ol>\n<p>Every explanation carries one confidence label:</p>\n<ul>\n"
        + "".join(f"<li>{_label(k)}: {e(LABEL_DEFS[k])}</li>\n" for k in LABELS)
        + "</ul></section>\n"
        + "".join(_guide_section(fid) for fid in FEATURES)
        + "<section><h2>Examples</h2>\n" + figs + "\n</section>\n"
        '<noscript>Enable JavaScript for the terrains.</noscript>\n'
        '<script src="/static/terrain.js" defer></script>'
    )
    return _page("Guide - model-viz", body)
