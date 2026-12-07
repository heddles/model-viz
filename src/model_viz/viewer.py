"""Server-rendered HTML pages (one local script, no external resources)."""

from __future__ import annotations

import html
import json
import math
import re
from urllib.parse import quote

from model_viz.explain import FEATURES, GROUND_RULES, LABEL_DEFS, LABELS, SOURCES
from model_viz.fingerprint import classify, layer_of
from model_viz.guide import EXAMPLES


_INLINE = "html{background:#0f1218;color:#e6e8eb}"


def _nav(current: str = "") -> str:
    def a(href: str, text: str, key: str) -> str:
        cur = ' aria-current="page"' if key == current else ""
        return f'<a href="{href}"{cur}>{text}</a>'
    return ('<nav class="topnav" aria-label="Main">' + a("/view", "Models", "models")
            + a("/guide", "Guide", "guide") + a("/view#compare", "Compare", "compare") + "</nav>")


def _head(title: str, current: str = "", bar: str = "") -> str:
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n"
        f"<style>{_INLINE}</style>\n"
        '<link rel="stylesheet" href="/static/app.css">\n<script src="/static/switcher.js" defer></script>\n</head>\n<body>\n'
        + (bar or f'<header class="topbar"><a class="brand" href="/view">model-viz</a>{_nav(current)}</header>\n')
    )


def _terrain_canvas(model_id: str, canvas_id: str, label: str, group: str = "", theme: str = "", defer: bool = False) -> str:
    e = html.escape
    url = "/api/models/" + quote(model_id, safe="") + "/terrain"
    status_url = url + "/status"
    grp = f' data-group="{e(group, quote=True)}"' if group else ""
    if theme:
        grp += f' data-theme="{e(theme, quote=True)}"'
    if defer:
        grp += " data-defer"
    return (
        f'<figure class="terrain-fig{" dark" if theme == "dark" else ""}"><canvas class="terrain-gl" id="{e(canvas_id, quote=True)}" width="720" height="480" '
        f'data-terrain-url="{e(url, quote=True)}" data-status-url="{e(status_url, quote=True)}" data-model="{e(model_id, quote=True)}"{grp} '
        f'aria-label="{e("Terrain of " + label, quote=True)}"></canvas>\n'
        f'<figcaption>{e(label)} <span class="terrain-status" role="status">Loading terrain...</span></figcaption></figure>'
    )


def _explain_p(fid: str, cls: str) -> str:
    f = FEATURES[fid]
    return (f'<p class="{cls}"><span class="may-mean">{html.escape(f["may_mean"])}</span> '
            f'{_label(f["label"])} <a href="/guide#{fid}">What this means</a></p>\n')


def _label_of(names: dict | None, mid: str) -> str:
    n = (names or {}).get(mid)
    return n if isinstance(n, str) and n else mid


def _options(choices: list[tuple[str, str]], selected: str) -> str:
    return "".join(
        f'<option value="{html.escape(i, quote=True)}"{" selected" if i == selected else ""}>{html.escape(n)}</option>'
        for i, n in choices)


def _model_switch(current: str, choices: list[tuple[str, str]] | None) -> str:
    """A select that opens another hosted model's page (switcher.js); nothing when there is no other model."""
    if not choices or len(choices) < 2:
        return ""
    return ('<label class="switcher">Model <select class="model-switch" data-switch="model" '
            f'aria-label="Switch model">{_options(choices, current)}</select></label>')


def render_compare(a_id: str, b_id: str, names: dict | None = None,
                   choices: list[tuple[str, str]] | None = None) -> str:
    e = html.escape
    an, bn = _label_of(names, a_id), _label_of(names, b_id)
    pick = ""
    if choices and len(choices) >= 2:
        pick = (
            '<form action="/compare" method="get" class="row compare-pick" id="compare-pick">\n'
            f'<label>A <select name="a" data-switch="a" aria-label="Model A">{_options(choices, a_id)}</select></label>\n'
            '<button type="button" id="compare-swap" title="Swap A and B" aria-label="Swap A and B">\u21c4</button>\n'
            f'<label>B <select name="b" data-switch="b" aria-label="Model B">{_options(choices, b_id)}</select></label>\n'
            '<button type="submit">Compare</button>\n</form>\n')
    body = (
        f"<h1>Compare {e(an)} vs {e(bn)}</h1>\n"
        '<p><a href="/view">Back to models</a></p>\n'
        + pick +
        '<div class="compare">\n'
        + _terrain_canvas(a_id, "terrain-a", an, "cmp") + "\n"
        + _terrain_canvas(b_id, "terrain-b", bn, "cmp")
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
    return _page(f"Compare {an} vs {bn} - model-viz", body, "compare")


def _item(e: dict) -> str:
    i = e["id"]
    label = _label_of({i: e.get("name")}, i)
    ident = f' <span class="model-id muted small">{html.escape(i)}</span>' if label != i else ""
    q = html.escape(quote(i, safe=""), quote=True)
    if e.get("error") is not None:
        return (f'<li>{html.escape(label)}{ident} '
                f'<span class="unreadable">(unreadable: {html.escape(str(e["error"]))})</span></li>')
    n = e.get("tensor_error_count") or 0
    extra = f' <span class="tensor-errors">({n} tensor error{"s" if n != 1 else ""})</span>' if n > 0 else ""
    meta = []
    if isinstance(e.get("format"), str):
        meta.append(f'<span class="chip">{html.escape(e["format"])}</span>')
    if _num(e.get("tensor_count")):
        meta.append(f'<span class="chip">{int(e["tensor_count"]):,} tensors</span>')
    chips = f'<div class="chips">{"".join(meta)}</div>' if meta else ""
    return (f'<li class="model-card" data-model-id="{html.escape(i, quote=True)}">'
            f'<a href="/view/{q}">{html.escape(label)}</a>{ident}{extra}{chips}</li>')


def render_index(entries: list[dict]) -> str:
    """Render the index page; entries are dicts with "id" and optional "error".

    Errored entries are shown as non-link text marked unreadable. Facts for each
    model are fetched lazily by /static/index.js from the catalog endpoint.
    """
    if entries:
        body = '<ul class="model-grid">\n' + "\n".join(_item(e) for e in entries) + "\n</ul>"
    else:
        body = "<p>No models found.</p>"
    ok = [e["id"] for e in entries if e.get("error") is None]
    labels = {e["id"]: _label_of({e["id"]: e.get("name")}, e["id"]) for e in entries}
    if len(ok) >= 2:
        opt = lambda sel: _options([(i, labels[i]) for i in ok], sel)  # noqa: E731
        body += (
            '\n<section id="compare" class="card"><h2>Compare two models</h2>\n'
            '<form action="/compare" method="get" class="row">\n'
            f'<label>A <select name="a">{opt(ok[0])}</select></label>\n'
            f'<label>B <select name="b">{opt(ok[1])}</select></label>\n'
            '<button type="submit">Compare</button>\n</form>\n'
            f'<p><a href="/compare?a={quote(ok[0], safe="")}&amp;b={quote(ok[1], safe="")}">'
            f"Compare {html.escape(labels[ok[0]])} and {html.escape(labels[ok[1]])}</a></p></section>"
        )
    return _page(
        "model-viz",
        "<h1>Models</h1>\n"
        '<p class="muted lead">The models served by this instance, as reported by '
        "/api/models. Open one to explore its tensors and what their patterns may mean.</p>\n"
        f'{body}\n<script src="/static/index.js" defer></script>',
        "models",
    )


def _page(title: str, body: str, current: str = "") -> str:
    return _head(title, current) + f'<main class="page">\n{body}\n</main>\n</body>\n</html>\n'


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


_GROUP_ORDER = ("attention", "norm", "router", "shared_expert", "experts", "mlp", "embedding", "output", "other")
_LAYER_PREFIX = re.compile(r"^.*?(?:layers|blk|blocks?|h)\.\d+\.")
_EXPERT_RE = re.compile(r"^(.*?\.experts\.)(\d+)(\..*)$")
FAMILY_MIN = 8
GALLERY_MAX = 300


def _group_of(name: str) -> str:
    n = name.lower()
    if "embed" in n or "tok_embd" in n or "wte" in n:
        return "embedding"
    if "lm_head" in n or n in ("output.weight", "output"):
        return "output"
    if "shared_expert" in n or "shexp" in n:
        return "shared_expert"
    if "expert" in n or "_exps" in n:
        return "experts"
    if "norm" in n:
        return "norm"
    if "router" in n or "ffn_gate_inp" in n or re.search(r"\.gate\.(weight|bias)$", n):
        return "router"
    if "attn" in n or "attention" in n:
        return "attention"
    if "mlp" in n or "ffn" in n:
        return "mlp"
    return "other"


def build_fallback_catalog(model_id: str, rows: list[dict]) -> dict:
    """A compact catalog (layers, expert families) built from tensor headers alone.

    Used when no catalog is passed in; the shape follows the /api/models/<id>/catalog contract.
    """
    layers: dict[int | None, list[dict]] = {}
    fams: dict[tuple, dict] = {}
    for r in rows:
        name = str(r.get("name", ""))
        ly = classify(name)[0]
        rest = _LAYER_PREFIX.sub("", name, count=1) if ly is not None else name
        shape = [int(d) for d in (r.get("shape") or []) if isinstance(d, int)]
        dtype = str(r.get("dtype", ""))
        grp = _group_of(name)
        bucket = layers.setdefault(ly, [])
        leaf = {"kind": "tensor", "name": name, "label": rest, "dtype": dtype, "shape": shape, "group": grp}
        m = _EXPERT_RE.match(name)
        if not m:
            bucket.append(leaf)
            continue
        tpl = m.group(1) + "{E}" + m.group(3)
        fam = fams.get((ly, tpl))
        if fam is None:
            lab = _LAYER_PREFIX.sub("", tpl, count=1) if ly is not None else tpl
            fam = fams[(ly, tpl)] = {"kind": "family", "template": tpl, "label": re.sub(r"\.weight$", "", lab),
                                     "count": 0, "indices": [], "dtypes": [], "shape": shape, "group": grp, "_rows": []}
            bucket.append(fam)
        fam["count"] += 1
        fam["indices"].append(int(m.group(2)))
        if dtype not in fam["dtypes"]:
            fam["dtypes"].append(dtype)
        if fam["count"] < FAMILY_MIN:
            fam["_rows"].append(leaf)
    out = []
    for ly in sorted(layers, key=lambda k: (k is None, k if k is not None else 0)):
        items: list[dict] = []
        for it in layers[ly]:
            if it["kind"] == "family":
                small = it.pop("_rows")
                if it["count"] < FAMILY_MIN:
                    items.extend(small)
                    continue
                it["indices"].sort()
                it["first"], it["last"] = it["indices"][0], it["indices"][-1]
                if it["indices"] == list(range(it["first"], it["last"] + 1)):
                    del it["indices"]
            items.append(it)
        items.sort(key=lambda it: _GROUP_ORDER.index(it["group"]))
        out.append({"layer": ly, "label": "Other" if ly is None else f"Layer {ly}", "hidden_aux": 0, "items": items})
    return {
        "model": {"id": model_id, "format": "", "tensor_count": len(rows), "config": None,
                  "describe": {"title": model_id, "facts": [["Tensors", f"{len(rows):,}"]], "what": ""}},
        "tensor_count": len(rows), "layers": out,
    }


def _json_script(obj: object) -> str:
    """JSON for a <script type=application/json> block: nothing in it can close the tag."""
    text = json.dumps(obj, separators=(",", ":"))
    for ch, rep in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"), (" ", "\\u2028"), (" ", "\\u2029")):
        text = text.replace(ch, rep)
    return text


def _filter_catalog(cat: dict, layer: int | None) -> dict:
    if layer is None:
        return cat
    out = dict(cat)
    out["layers"] = [ly for ly in cat.get("layers", []) if ly.get("layer") == layer]
    return out


def _gallery(model_id: str, rows: list[dict]) -> str:
    """Per-tensor sections with lazy renders (only for a ?layer=N page)."""
    e = html.escape
    cols = ("mean", "std", "l2_norm", "zero_fraction", "nonfinite_count")
    head = "".join(f"<th>{c}</th>" for c in ("name", "dtype", "shape") + cols)
    shown = rows[:GALLERY_MAX]
    secs = []
    for r in shown:
        name = str(r.get("name", ""))
        shape = r.get("shape") or []
        shape_s = "×".join(str(d) for d in shape) if shape else "scalar"
        src = f"/api/models/{quote(model_id, safe='')}/render.png?tensor={quote(name, safe='')}"
        cells = [e(name), e(str(r.get("dtype", ""))), e(shape_s)]
        stat_cells = "".join(f'<td data-stat="{c}">…</td>' for c in cols)
        secs.append(
            f'<section class="tensor">\n<h3>{e(name)}</h3>\n<table data-stats-for="{e(name, quote=True)}">\n<tr>{head}</tr>\n'
            f"<tr>{''.join(f'<td>{c}</td>' for c in cells)}{stat_cells}</tr>\n</table>\n"
            f'<img data-src="{src}" alt="{e(name)}" loading="lazy">\n</section>'
        )
    more = f'<p class="muted">Showing the first {GALLERY_MAX} of {len(rows)} tensors.</p>' if len(rows) > len(shown) else ""
    return (
        '<section class="card gallery"><h2>Gallery</h2>\n<p class="muted">Every tensor of this layer, with its statistics '
        "and render. Opened lazily.</p>\n"
        '<details class="layer-group"><summary>Show all renders</summary>\n' + "\n".join(secs) + "\n</details>\n"
        + more + '<p id="stats-status" role="status"></p>\n</section>\n<script src="/static/model.js" defer></script>'
    )


def render_model(model_id: str, rows: list[dict], layer: int | None = None, terrain: dict | None = None,
                 catalog: dict | None = None, name: str | None = None,
                 choices: list[tuple[str, str]] | None = None) -> str:
    """Render the explorer page for one model.

    ``catalog`` is the compact catalog (``model_viz.catalog.build_catalog``); when omitted a
    fallback is built from ``rows``. With ``layer`` only that layer is embedded and preselected.
    """
    e = html.escape
    qid = quote(model_id, safe="")
    if layer is not None:
        rows = [r for r in rows if layer_of(str(r.get("name", ""))) == layer]
    cat = catalog if isinstance(catalog, dict) else build_fallback_catalog(model_id, rows)
    if layer is not None and catalog is not None:
        cat = _filter_catalog(cat, layer)
    model = cat.get("model") if isinstance(cat.get("model"), dict) else {}
    desc = model.get("describe") if isinstance(model.get("describe"), dict) else {}
    title = name if isinstance(name, str) and name else str(desc.get("title") or model_id)
    facts = [f for f in desc.get("facts", []) if isinstance(f, (list, tuple)) and len(f) == 2]
    chips = "".join(f'<span class="chip"><span class="k">{e(str(k))}</span> {e(str(v))}</span>' for k, v in facts)
    sub = f" – Layer {int(layer)}" if layer is not None else ""
    bar = (
        f'<header class="topbar"><a class="brand" href="/view">model-viz</a>'
        f'<div class="model-head"><h1>{e(title)}{sub}</h1><div class="chips">{chips}</div></div>'
        f'{_model_switch(model_id, choices)}{_nav()}</header>\n'
    )
    parts: list[str] = []
    if layer is not None:
        parts.append(f'<p class="crumbs"><a href="/view/{qid}">All layers</a></p>')
    if not rows:
        parts.append('<p class="empty">No tensors.</p>')
    else:
        what = str(desc.get("what") or "")
        parts.append(
            f'<div class="app" id="app" data-model="{e(qid, quote=True)}" '
            f'data-layer="{"" if layer is None else int(layer)}" '
            f'data-catalog-url="/api/models/{e(qid, quote=True)}/catalog" '
            f'data-inspect-url="/api/models/{e(qid, quote=True)}/inspect" '
            f'data-render-url="/api/models/{e(qid, quote=True)}/render.png?tensor=" '
            f'data-channels-url="/api/models/{e(qid, quote=True)}/channels">\n'
            '<aside class="pane sidebar" aria-label="Tensors">\n<h2>Tensors</h2>\n'
            '<input id="search" type="search" placeholder="Search tensors  (press /)" autocomplete="off" '
            'spellcheck="false" aria-label="Search tensors">\n'
            '<div id="search-meta" class="muted small" aria-live="polite"></div>\n'
            '<div id="tensor-list" class="tensor-list" role="listbox" aria-label="Tensor list"></div>\n</aside>\n'
            '<section class="pane picture" aria-label="Picture">\n'
            '<div class="tabs" role="tablist"><button role="tab" id="tab-heat" aria-selected="true" data-tab="heat">Heatmap</button>'
            '<button role="tab" id="tab-3d" aria-selected="false" data-tab="3d">3D</button>'
            '<button role="tab" id="tab-raw" aria-selected="false" data-tab="raw">Raw render</button>'
            '<span id="tensor-name" class="tensor-name" title=""></span></div>\n'
            '<div id="picture-body" class="picture-body">\n'
            '<div id="view-heat" class="view"><div class="controls">'
            '<label id="color-wrap">Colour by <select id="color-by"><option value="mean">Average (signed)</option>'
            '<option value="rms">Size (RMS)</option><option value="maxabs">Peak |w|</option></select></label>'
            '<label class="check" id="compress-wrap"><input type="checkbox" id="compress"> Compress extremes</label>'
            '<canvas id="legend" width="320" height="50" aria-label="Colour bar"></canvas></div>'
            '<div class="stage"><canvas id="heat" aria-label="Heatmap of the selected tensor"></canvas>'
            '<div id="heat-tip" class="tip" hidden></div></div></div>\n'
            '<div id="view-3d" class="view" hidden><div class="controls">'
            '<button type="button" data-preset="reset">Reset view</button>'
            '<button type="button" data-preset="top">Top</button>'
            '<button type="button" data-preset="rows">Side (rows)</button>'
            '<button type="button" data-preset="cols">Side (cols)</button>'
            '<label>Height <select id="gl-gain"><option value="1">\u00d71</option><option value="2" selected>\u00d72</option>'
            '<option value="4">\u00d74</option><option value="8">\u00d78</option></select></label>'
            '<span id="gl-hint" class="muted small">Drag to rotate, scroll to zoom. Height is the block average on a fixed symlog scale.</span></div>'
            '<div class="stage"><canvas id="gl" aria-label="3D view of the selected tensor"></canvas>'
            '<div id="gl-labels" class="gl-labels"></div><div id="gl-readout" class="tip" hidden></div></div>'
            '<p id="gl-status" class="muted small" role="status"></p></div>\n'
            '<div id="view-raw" class="view" hidden><p class="muted small">The server\'s own render of this tensor '
            '(one pixel per sampled weight, colour by sign and size).</p>'
            '<img id="raw-img" alt="Raw render of the selected tensor"></div>\n'
            '<p id="picture-status" class="muted" role="status"></p></div>\n</section>\n'
            '<section class="pane panel" aria-label="What you are looking at" id="panel"><p class="muted">'
            + (e(what) if what else "Select a tensor to see what it is.") + "</p></section>\n</div>\n"
            f'<script type="application/json" id="catalog">{_json_script(cat)}</script>\n'
            "<noscript><p>Enable JavaScript for the explorer; the terrain below still works.</p></noscript>"
        )
        if layer is not None:
            parts.append(_gallery(model_id, rows))
    parts.append(_overview(model_id, render_findings(terrain, model_id) if rows else ""))
    scripts = ["common.js"] + (["viewer.js", "heatmap.js", "panel.js", "explorer.js"] if rows else []) + ["terrain.js", "overview.js"]
    parts.append("".join(f'<script src="/static/{n}" defer></script>\n' for n in scripts))
    return (_head(f"{title} - model-viz", "", bar) + '<main class="page wide">\n' + "\n".join(parts)
            + "\n</main>\n</body>\n</html>\n")


def _overview(model_id: str, findings_html: str) -> str:
    """The whole-model overview: aligned 2-D charts, a map / 3D tab and an explanation panel (filled by overview.js)."""
    e = html.escape
    qid = quote(model_id, safe="")
    base = f"/api/models/{qid}/terrain"
    loading = '<p class="muted small ov-status" role="status">Loading\u2026</p>'
    attrs = (f'data-model="{e(model_id, quote=True)}" data-terrain-url="{e(base, quote=True)}" '
             f'data-status-url="{e(base + "/status", quote=True)}" data-explain-url="{e(base + "/explain", quote=True)}" '
             f'data-cell-url="{e(base + "/cell", quote=True)}" data-layer-url="{e("/view/" + qid + "?layer=", quote=True)}"')

    def chart(cid: str, title: str, sub: str, extra: str = "") -> str:
        return (f'<section class="ov-chart" id="{cid}" aria-label="{e(title, quote=True)}"><h3>{e(title)}</h3>'
                f'<p class="muted small ov-sub">{sub}</p><div class="ov-body" data-ov="{cid}">{loading}</div>{extra}</section>\n')

    gl_legend = (
        '<p class="muted small ov-legend">Surface = weight level (log10 RMS) per layer and channel bin. '
        "Purple band = norm gains, a different quantity (gains, not weights) on the same height axis; "
        "the gap between them is not part of the model.</p>")
    return (
        f'<section class="card overview" id="overview" {attrs}>\n<h2>Whole-model overview</h2>\n'
        '<p class="muted">How strong the weights are in every layer, how that compares with the rest of the model, '
        "and which layers are built differently. Click a layer anywhere to open it.</p>\n"
        '<div class="ov-grid">\n<div class="ov-main">\n'
        + chart("ov-profile", "Layer profile",
                "Weight level of each layer as a % difference from the model's median RMS. The line is the layer's median; "
                "the shaded band is the middle 80% of its channel bins (p10 to p90).")
        + chart("ov-strip", "Layer types", "How each layer is built. Same layer positions as the profile above.")
        + chart("ov-norms", "Norm gains",
                "Norm gain: how strongly each block scales its normalized input. Median effective gain per layer; "
                "a different quantity from the weights, so it has its own chart.")
        + '<section class="ov-chart" id="ov-map" aria-label="Layer by channel map">'
        '<div class="tabs" role="tablist"><button type="button" role="tab" id="ov-tab-map" aria-selected="true" data-ovtab="map">Layer \u00d7 channel map</button>'
        '<button type="button" role="tab" id="ov-tab-3d" aria-selected="false" data-ovtab="3d">3D terrain</button></div>\n'
        '<div id="ov-view-map" class="ov-view"><p class="muted small ov-sub">Rows are layers, columns are channel bins (real channel indices). '
        "Colour is the weight level as a % difference from the model median.</p>"
        '<div class="controls"><label class="check"><input type="checkbox" id="ov-compress"> Compress extremes</label>'
        '<canvas id="ov-legend" width="320" height="50" aria-label="Colour bar"></canvas></div>'
        '<div class="ov-body ov-mapbody" data-ov="map">' + loading + '</div></div>\n'
        '<div id="ov-view-3d" class="ov-view" hidden><div class="controls">'
        '<label>Vertical exaggeration <select id="ov-ymul"><option value="0.5">\u00d70.5</option><option value="1" selected>\u00d71</option>'
        '<option value="2">\u00d72</option><option value="4">\u00d74</option><option value="8">\u00d78</option></select></label>'
        '<span class="muted small">Drag to rotate, scroll to zoom, click to open a layer.</span></div>\n'
        + _terrain_canvas(model_id, "terrain", model_id, theme="dark", defer=True)
        + "\n" + gl_legend + "</div>\n</section>\n"
        '<noscript><p>Enable JavaScript for the overview charts.</p></noscript>\n</div>\n'
        '<aside class="pane panel ov-panel" id="ov-panel" aria-label="What you are looking at">'
        '<div id="ov-panel-body"><div class="skel" style="width:70%"></div><div class="skel" style="width:90%"></div>'
        '<div class="skel" style="width:80%"></div></div>\n'
        '<details class="raw-findings"><summary>Raw findings</summary>\n' + findings_html + "\n</details></aside>\n</div>\n</section>"
    )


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
        f'<figure class="terrain-fig"><canvas class="terrain-gl" id="example-{n}" width="720" height="480" '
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
    return _page("Guide - model-viz", body, "guide")
