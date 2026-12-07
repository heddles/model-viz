"""Server-rendered HTML pages (one local script, no external resources)."""

from __future__ import annotations

import html
import json
import math
import re
from urllib.parse import quote

from model_viz.explain import FEATURES, GROUND_RULES, LABEL_DEFS, LABELS, NK, SOURCES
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
        '<link rel="preload" href="/static/fonts/HankenGrotesk-Regular.woff2" as="font" type="font/woff2" crossorigin>\n'
        '<link rel="stylesheet" href="/static/app.css">\n<link rel="stylesheet" href="/static/design.css">\n'
        '<script src="/static/ui.js" defer></script>\n<script src="/static/switcher.js" defer></script>\n</head>\n<body>\n'
        + (bar or f'<header class="topbar"><a class="brand" href="/view">model-viz</a>{_nav(current)}</header>\n')
    )


def _terrain_canvas(model_id: str, canvas_id: str, label: str, group: str = "", theme: str = "", defer: bool = False,
                    axes: bool = False, size: tuple[int, int] = (720, 480), dist: float | None = None) -> str:
    e = html.escape
    url = "/api/models/" + quote(model_id, safe="") + "/terrain"
    status_url = url + "/status"
    grp = f' data-group="{e(group, quote=True)}"' if group else ""
    if theme:
        grp += f' data-theme="{e(theme, quote=True)}"'
    if defer:
        grp += " data-defer"
    if axes:
        grp += " data-axes"
    if dist:
        grp += f' data-dist="{dist}"'
    return (
        f'<figure class="terrain-fig{" dark" if theme == "dark" else ""}"><canvas class="terrain-gl" id="{e(canvas_id, quote=True)}" width="{size[0]}" height="{size[1]}" '
        f'data-terrain-url="{e(url, quote=True)}" data-status-url="{e(status_url, quote=True)}" data-model="{e(model_id, quote=True)}"{grp} '
        f'aria-label="{e("Terrain of " + label, quote=True)}"></canvas>\n'
        f'<figcaption>{e(label)} <span class="terrain-status" role="status">Loading terrain...</span></figcaption></figure>'
    )


def _explain_p(fid: str, cls: str) -> str:
    f = FEATURES[fid]
    return (f'<p class="{cls}"><span class="may-mean">{html.escape(f["may_mean"])}</span> '
            f'{_label(f["label"])} <a href="/guide#{fid}">What this means</a></p>\n')


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "x"


def _info(label: str, body: str, align: str = "") -> str:
    """A small ? button that opens a popover (ui.js). Everything explanatory lives here, closed by default."""
    i = "info-" + _slug(label)
    cls = "info-pop" + (f" {align}" if align else "")
    return (f'<span class="info-wrap"><button type="button" class="info" aria-label="About {html.escape(label, quote=True)}" '
            f'aria-expanded="false" aria-controls="{i}">?</button><span class="{cls}" id="{i}" role="note" hidden>{body}</span></span>')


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
    diff_url = e("/api/analysis/terrain-diff?a=" + quote(a_id, safe="") + "&b=" + quote(b_id, safe=""), quote=True)
    diff_tip = ("<strong>What it shows:</strong> the difference in weight size (log10 RMS, B minus A) for every layer and channel slice "
                "where the two models line up. Blue: B is lower. Orange: B is higher.<br><strong>Look for:</strong> a vertical band "
                "(the same channels differ in many layers), a horizontal band (one layer differs), or mostly pale cells (the models "
                "are close). " + e(FEATURES["quantization"]["may_mean"]) + " " + _label(FEATURES["quantization"]["label"]))
    body = (
        f"<h1>{e(an)} <span class=\"vs\">against</span> {e(bn)}</h1>\n"
        + pick +
        '<section id="scope-model" class="view-pane" aria-label="Whole models side by side">\n'
        '<div class="hero-bar"><span class="sub">Same height scale and offset, so larger weights stand higher.</span>'
        '<label class="check"><input type="checkbox" id="cmp-axes" checked> Axes</label></div>\n'
        '<div class="compare">\n'
        + _terrain_canvas(a_id, "terrain-a", an, "cmp", theme="dark", axes=True) + "\n"
        + _terrain_canvas(b_id, "terrain-b", bn, "cmp", theme="dark", axes=True)
        + "\n</div>\n"
        '<details class="drawer"><summary>Read these terrains</summary><div class="drawer-body">' + _axes_legend() + '</div></details>\n'
        + f'<section id="terrain-diff" data-diff-url="{diff_url}" data-a="{e(a_id, quote=True)}" data-b="{e(b_id, quote=True)}">\n'
        f'<header class="sec-head"><h2>Where they differ</h2>{_info("the difference map", diff_tip)}</header>\n'
        '<p class="diff-status sub" role="status">Loading difference...</p>\n'
        '<div class="diff-map"></div>\n<p class="diff-summary sub"></p>\n<ol class="diff-top"></ol>\n</section>\n'
        '<details class="drawer"><summary>What the differences may mean</summary><div class="drawer-body">'
        '<section id="compare-findings" class="findings"><ul>\n'
        + "\n".join(_finding(t, f) for t, f in (
            ("Level: how high one model stands above the other.", "level"),
            ("Quantization change: the cells that differ in the difference map.", "quantization"),
            ("Norm band: the shaded band of per-layer norms in each terrain.", "norms"),
            ("Similar terrains: a small distance between the two.", "similar")))
        + "\n</ul></section></div></details>\n</section>\n"
        '<section id="scope-tensor" class="view-pane" aria-label="Open a layer">\n'
        '<header class="sec-head"><h2>Open a layer</h2></header>\n'
        + f'<div class="drill" id="compare-drill" data-a="{e(a_id, quote=True)}" data-b="{e(b_id, quote=True)}" '
        f'data-a-name="{e(an, quote=True)}" data-b-name="{e(bn, quote=True)}">\n'
        '<p class="sub" id="compare-drill-status">Looking for the layers that differ most\u2026</p>\n'
        '<ul id="compare-drill-list" class="drill-list"></ul>\n'
        '<form class="row drill-any" id="compare-drill-any"><label>Layer <input type="number" min="0" '
        'id="drill-n" value="0" aria-label="Layer number"></label> <button type="button" data-open="a">Open in '
        + e(an) + '</button> <button type="button" data-open="b">Open in ' + e(bn) + '</button></form>\n</div>\n</section>\n'
        '<noscript>Enable JavaScript for the terrains.</noscript>\n'
        '<script src="/static/terrain.js" defer></script>\n'
        '<script src="/static/scope.js" defer></script>'
    )
    return (_head(f"{an} against {bn} - model-viz", "compare")
            + f'<main class="page" data-views="stack">\n{body}\n</main>\n</body>\n</html>\n')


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
    """Render the model page: a hero terrain and four charts (whole model), and the layer inspector, one view at a time.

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
    keep = ("Layers", "Hidden size", "Format")
    facts = [f for f in desc.get("facts", []) if isinstance(f, (list, tuple)) and len(f) == 2 and f[0] in keep]
    facts_html = "".join(f'<span class="fact"><span class="k">{e(str(k))}</span> {e(str(v))}</span>' for k, v in facts)
    sub = f", layer {int(layer)}" if layer is not None else ""
    bar = (
        f'<header class="topbar"><a class="brand" href="/view">model-viz</a>'
        f'<div class="model-head"><h1>{e(title)}{e(sub)}</h1><div class="facts">{facts_html}</div></div>'
        f'{_model_switch(model_id, choices)}{_nav()}</header>\n'
    )
    inspector: list[str] = []
    if not rows:
        inspector.append('<p class="empty">No tensors.</p>')
    else:
        what = str(desc.get("what") or "")
        kpi_skel = "".join('<div class="kpi skel-tile"><div class="skel" style="width:55%"></div><div class="skel" style="width:35%;height:1.6rem"></div></div>' for _ in range(4))
        map_tip = ("<strong>What it shows:</strong> the tensor as a grid of weights. Across: columns (what the layer reads). Down: rows (what "
                   "it writes). Each cell is a block of weights, coloured by its average, size or peak (\u201cColour by\u201d).<br>"
                   "<strong>Look for:</strong> a vertical stripe (one input channel far from the rest), a horizontal band (an output "
                   "feature, or a group such as an attention head) and isolated bright cells (outlier weights, pinned when found).")
        surf_tip = ("<strong>What it shows:</strong> the same blocks as a surface. Height and colour follow \u201cHeight shows\u201d on a fixed scale "
                    "that is never rescaled per tensor, so larger weights really look taller.<br><span id=\"gl-guide\" class=\"gl-guide\"></span>")
        inspector.append(
            f'<div class="app" id="app" data-model="{e(qid, quote=True)}" '
            f'data-layer="{"" if layer is None else int(layer)}" '
            f'data-catalog-url="/api/models/{e(qid, quote=True)}/catalog" '
            f'data-inspect-url="/api/models/{e(qid, quote=True)}/inspect" '
            f'data-render-url="/api/models/{e(qid, quote=True)}/render.png?tensor=" '
            f'data-channels-url="/api/models/{e(qid, quote=True)}/channels">\n'
            '<aside class="sidebar" aria-label="Tensors">\n'
            '<input id="search" type="search" placeholder="Find a tensor (press /)" autocomplete="off" '
            'spellcheck="false" aria-label="Find a tensor">\n'
            '<div id="search-meta" class="muted small" aria-live="polite"></div>\n'
            '<div id="tensor-list" class="tensor-list" role="listbox" aria-label="Tensor list"></div>\n</aside>\n'
            '<section class="picture" aria-label="Picture">\n'
            '<div class="tabs" role="tablist"><button role="tab" id="tab-heat" aria-selected="true" data-tab="heat">2D map</button>'
            '<button role="tab" id="tab-3d" aria-selected="false" data-tab="3d">3D surface</button>'
            '<button role="tab" id="tab-raw" aria-selected="false" data-tab="raw">Raw</button>'
            '<span id="tensor-name" class="tensor-name" title=""></span></div>\n'
            '<div id="picture-body" class="picture-body">\n'
            '<div id="view-heat" class="view"><div class="controls">'
            '<label id="color-wrap">Colour <select id="color-by"><option value="mean">Average (signed)</option>'
            '<option value="rms">Size (RMS)</option><option value="maxabs">Peak |w|</option></select></label>'
            '<label class="check" id="compress-wrap"><input type="checkbox" id="compress"> Compress extremes</label>'
            '<label class="check" id="pins-wrap" hidden><input type="checkbox" id="pins-toggle" checked> Pin outliers</label>'
            f'{_info("the map", map_tip)}'
            '<canvas id="legend" width="320" height="50" aria-label="Colour bar"></canvas></div>'
            '<div class="stage"><canvas id="heat" aria-label="Heatmap of the selected tensor"></canvas>'
            '<div id="heat-tip" class="tip" hidden></div></div></div>\n'
            '<div id="view-3d" class="view" hidden><div class="controls">'
            '<span class="btn-group"><button type="button" data-preset="reset">Reset</button>'
            '<button type="button" data-preset="top">Top</button>'
            '<button type="button" data-preset="rows">Side</button></span>'
            '<label>Height <select id="gl-metric"><option value="rms" selected>Size (RMS)</option>'
            '<option value="mean">Average (signed)</option><option value="maxabs">Peak |w|</option></select></label>'
            '<label>Stretch <select id="gl-gain"><option value="1">\u00d71</option><option value="2" selected>\u00d72</option>'
            '<option value="4">\u00d74</option><option value="8">\u00d78</option></select></label>'
            f'{_info("the surface", surf_tip)}'
            '<canvas id="gl-legend" width="320" height="50" aria-label="Colour bar of the 3D surface"></canvas></div>'
            '<div class="stage"><canvas id="gl" aria-label="3D view of the selected tensor"></canvas>'
            '<div id="gl-labels" class="gl-labels"></div><div id="gl-readout" class="tip" hidden></div></div>'
            '<p id="gl-status" class="sub" role="status"></p></div>\n'
            '<div id="view-raw" class="view" hidden><img id="raw-img" alt="Raw render of the selected tensor"></div>\n'
            '<p id="picture-status" class="muted" role="status"></p></div>\n</section>\n</div>\n'
            '<div class="pills" id="pill-bar" aria-label="Outliers" hidden></div>\n'
            '<div class="minis" id="mini-charts">'
            '<figure class="mini" id="mini-spectrum"></figure><figure class="mini" id="mini-balance"></figure>'
            '<figure class="mini" id="mini-hist"></figure></div>\n'
            '<details class="drawer" id="details-drawer"><summary>Details and methodology</summary>'
            '<div class="drawer-body" id="panel" aria-label="Details">'
            + (f'<p class="detail-what">{e(what)}</p>' if what else "") + "</div></details>\n"
            f'<script type="application/json" id="catalog">{_json_script(cat)}</script>\n'
            "<noscript><p>Enable JavaScript for the explorer.</p></noscript>"
        )
        if layer is not None:
            inspector.append(_gallery(model_id, rows))
    overview = _overview(model_id, render_findings(terrain, model_id) if rows else "", choices, title)
    head_sub = f"Layer {int(layer)}: choose one of its tensors" if layer is not None else "Choose a tensor from the list"
    model_view = f'<section id="scope-model" class="view-pane" aria-label="Whole model">\n{overview}</section>\n'
    if rows or layer is not None:
        header = (
            '<header class="tensor-head" id="inspect-banner" role="status"><div>'
            f'<h2 id="ib-title">{e(f"Layer {int(layer)}" if layer is not None else "Choose a tensor")}</h2>'
            f'<p class="sub" id="ib-sub">{e(head_sub)}</p></div><div class="ib-others" id="ib-others">'
            + (f'<a class="all-layers" href="/view/{e(qid, quote=True)}#scope-tensor">Show all layers</a>' if layer is not None else "")
            + '</div></header>\n'
            '<div class="kpis" id="kpi-strip" aria-live="polite" aria-label="Key readings">'
            + (kpi_skel if rows else "") + "</div>\n")
        tensor_view = ('<section id="scope-tensor" class="view-pane" aria-label="Layer inspector" hidden>\n'
                       + header + "\n".join(inspector)
                       + '<p class="footnote">Readings describe this tensor\u2019s weights, estimated without any data. '
                         'Large is not the same as important, and none of it measures capability.</p></section>\n')
    else:
        tensor_view = "\n".join(inspector) + "\n"   # "No tensors." for a model with none
    scripts = ["common.js", "terrain.js", "scope.js"] + (["viewer.js", "heatmap.js", "panel.js", "insights.js", "explorer.js"] if rows else []) + ["overview.js"]  # switcher.js loads from <head>; the goal check reads only the first five tags
    script_tags = "".join(f'<script src="/static/{n}" defer></script>\n' for n in scripts)
    choices_json = _json_script([{"id": i, "name": n} for i, n in (choices or [])])
    now = f"Layer {int(layer)}" if layer is not None else ""
    return (_head(f"{title} - model-viz", "", bar) + _scope_bar(now) + '<main class="page wide" data-views="switch">\n'
            + model_view + tensor_view
            + f'<script type="application/json" id="model-choices" data-current="{html.escape(model_id, quote=True)}">{choices_json}</script>\n'
            + script_tags + "\n</main>\n</body>\n</html>\n")


def _scope_bar(now: str = "", first: str = "Whole model", second: str = "Layer inspector") -> str:
    """The sticky segmented control. Both views stay in the page; scope.js shows one at a time on the model page."""
    return (
        '<nav class="scope-bar" id="scope-bar" aria-label="View">'
        '<div class="seg" role="tablist">'
        f'<a class="scope-tab" role="tab" href="#scope-model" data-scope="model" aria-selected="true">{html.escape(first)}</a>'
        f'<a class="scope-tab" role="tab" href="#scope-tensor" data-scope="tensor" aria-selected="false">{html.escape(second)}'
        f'<span class="tab-sub" id="scope-now">{html.escape(now)}</span></a></div></nav>\n')


def _label_chip(label: str) -> str:
    return _label(label) if label else ""


def _axes_legend() -> str:
    """What the three directions and the colour of a terrain are (matches terrain.js and terrain.py exactly)."""
    return (
        '<ul class="axes-legend">'
        '<li><strong>Left to right: hidden channel.</strong> The model\'s residual-stream width, channel 0 to the last; '
        'the same channel index means the same thing in every layer.</li>'
        '<li><strong>Front to back: layer depth.</strong> The first layer (the input end) to the last (the output end).</li>'
        '<li><strong>Height: weight size.</strong> log10 of the RMS of the weights that read or write that channel in that '
        'layer, on one fixed scale (one decade up is 10 times larger weights). The flat frame is the median; '
        'a cell above it is larger than typical.</li>'
        '<li><strong>Colour:</strong> darker purple is higher, lighter is lower. The facet shading only helps you see slope.</li>'
        '</ul>\n')


def _terrain_guide(model_id: str, choices: list[tuple[str, str]] | None = None, names: dict | None = None) -> str:
    """The content of the collapsed "Read this terrain" drawer: the axes, this model's measured shape (filled by
    overview.js from /terrain/explain), what shapes may mean and what the reference says about changing a model. Every
    reading and label comes from explain.FEATURES, the maintainer's reference."""
    e = html.escape

    def meaning(fid: str, lead: str) -> str:
        f = FEATURES[fid]
        return (f'<li><strong>{e(lead)}</strong> {e(f["may_mean"])} {_label(f["label"])} '
                f'<a href="/guide#{fid}">More</a></li>')

    sim, qz = FEATURES["similar"], FEATURES["quantization"]
    return (
        '<aside class="terrain-guide" id="ov-3d-guide" aria-label="How to read the terrain">\n'
        + _axes_legend() +
        '<h4>This model\'s shape</h4>\n'
        '<ul class="shape-lines" id="ov-shape"><li class="muted">Measuring the shape of this model\u2026</li></ul>\n'
        '<h4>What shapes may mean</h4>\n<ul class="shape-means">'
        '<li><strong>A flat blanket:</strong> every layer and channel has about the same weight size. This is the normal case, '
        'because the overall scale is set by the training recipe. It says nothing about quality.</li>'
        + meaning("ridges", "A ridge running front to back:")
        + meaning("depth", "A slope from front to back:")
        + meaning("steps", "A step between two layers:")
        + meaning("roughness", "A rough surface:")
        + '</ul>\n'
        '<h4>How changing the model changes this shape</h4>\n<ul class="shape-means">'
        f'<li><strong>Fine-tuning or quantizing:</strong> {e(sim["known"])} {_label(sim["known_label"])}</li>'
        f'<li><strong>To see exactly what moved:</strong> {e(qz["see"])} {e(qz["known"])} It is a measurement, '
        'not an inference.</li>'
        '<li><strong>A different data mix, recipe or removed layers</strong> (for example code against prose): the reference '
        'makes no claim about how these reshape ridges or valleys. '
        f'{_label(NK)} Compare two models to measure it on that pair.</li></ul>\n</aside>\n')


def _overview(model_id: str, findings_html: str, choices: list[tuple[str, str]] | None = None,
              name: str | None = None) -> str:
    """The whole-model view: the terrain as the hero, a strip of measured facts, a collapsed reading guide, an airy grid
    of four charts (each a title, one line and a ? popover) and the collapsed list of what stands out."""
    e = html.escape
    qid = quote(model_id, safe="")
    base = f"/api/models/{qid}/terrain"
    loading = '<p class="muted small ov-status" role="status">Loading\u2026</p>'
    attrs = (f'data-model="{e(model_id, quote=True)}" data-terrain-url="{e(base, quote=True)}" '
             f'data-status-url="{e(base + "/status", quote=True)}" data-explain-url="{e(base + "/explain", quote=True)}" '
             f'data-cell-url="{e(base + "/cell", quote=True)}" data-layer-url="{e("/view/" + qid + "?layer=", quote=True)}"')

    def chart(cid: str, title: str, sub: str, tip: str, extra: str = "", body_attr: str = "") -> str:
        return (f'<section class="ov-chart" id="{cid}" aria-label="{e(title, quote=True)}"><header><h3>{e(title)}</h3>'
                f'{_info(title, tip)}</header><p class="sub">{sub}</p>'
                f'<div class="ov-body{" ov-mapbody" if body_attr == "map" else ""}" data-ov="{body_attr or cid}">{loading}</div>{extra}</section>\n')

    others = [(i, n) for i, n in (choices or []) if i != model_id]
    compare = "".join(
        f'<a class="pill link" href="/compare?a={quote(model_id, safe="")}&amp;b={quote(i, safe="")}">Compare with {e(n)} \u2192</a>'
        for i, n in others[:3])
    return (
        f'<div class="overview" id="overview" {attrs}>\n'
        '<div class="hero">\n<div class="hero-bar"><span class="sub">Drag to rotate, scroll to zoom, click a spot to open its layer.</span>'
        '<label class="check"><input type="checkbox" id="ov-axes" checked> Axes</label>'
        '<label class="check">Height <select id="ov-ymul" aria-label="Vertical exaggeration"><option value="0.5">\u00d70.5</option>'
        '<option value="1" selected>\u00d71</option><option value="2">\u00d72</option><option value="4">\u00d74</option>'
        '<option value="8">\u00d78</option></select></label></div>\n'
        + _terrain_canvas(model_id, "terrain", name or model_id, theme="dark", axes=True, size=(1040, 560), dist=1.55) + "\n"
        f'<div class="strip" id="ov-pills" aria-label="Measured shape of this model">{compare}</div>\n</div>\n'
        '<details class="drawer" id="read-terrain"><summary>Read this terrain</summary><div class="drawer-body">'
        + _terrain_guide(model_id, choices) +
        '<p class="sub">The thin ribbon in front of the surface is the norm gains: scale factors, not weights, on the same height axis.</p>'
        '</div></details>\n'
        '<div class="chart-grid">\n'
        + chart("ov-profile", "Layer profile", "Weight size of each layer against the model median.",
                "<strong>What it shows:</strong> how large each layer's weights are, as a % difference from the model's median RMS "
                "(up is larger), by layer number (0 is the input end). The line is the layer's median; the band is the middle 80% of "
                "its channel bins.<br><strong>Look for:</strong> a flat line near 0% means the layers are built alike. A spike or a "
                "jump is a layer built differently (check the layer types). A steady slope is weight size changing with depth.")
        + chart("ov-strip", "Layer types", "How each layer is built.",
                "<strong>What it shows:</strong> how each layer is built (dense or mixture-of-experts feed-forward, full or sliding "
                "attention, weight storage), in the same layer positions as the profile.<br><strong>Look for:</strong> where the "
                "colour changes. A change of build is the usual reason for a jump in the profile.")
        + chart("ov-norms", "Norm gains", "The scale each layer's normalization applies.",
                "<strong>What it shows:</strong> the median scale factor each layer's normalization applies to its input (a "
                "multiplier; 1 means unchanged). A different quantity from the weights, so it has its own chart.<br>"
                "<strong>Look for:</strong> layers whose gain is much larger than the rest, or a gain that rises with depth. Large "
                "gains can mark the same outlier channels as a ridge.")
        + chart("ov-map", "Layer by channel", "Weight size for every layer and channel slice.",
                "<strong>What it shows:</strong> one row per layer (layer 0, the input end, at the top) and one column per slice of "
                "hidden channels. Colour is the weight size as a % difference from the model median: warm is larger, cool is smaller, "
                "grey is typical.<br><strong>Look for:</strong> a vertical stripe (the same channels large in many layers, a ridge), "
                "a horizontal band (a whole layer built differently) and isolated bright cells.",
                '<div class="controls"><label class="check"><input type="checkbox" id="ov-compress"> Compress extremes</label>'
                '<canvas id="ov-legend" width="320" height="50" aria-label="Colour bar"></canvas></div>', body_attr="map")
        + '</div>\n'
        '<noscript><p>Enable JavaScript for the overview charts.</p></noscript>\n'
        '<details class="drawer" id="ov-stands"><summary>What stands out</summary><div class="drawer-body">'
        '<aside class="ov-panel" id="ov-panel" aria-label="What stands out">'
        '<div id="ov-panel-body"><div class="skel" style="width:70%"></div><div class="skel" style="width:90%"></div>'
        '<div class="skel" style="width:80%"></div></div>\n'
        '<details class="raw-findings"><summary>Raw findings</summary>\n' + findings_html + "\n</details></aside>"
        '</div></details>\n</div>'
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
        + (
            '<section id="tensor-insights"><h2>Reading one tensor</h2>\n'
            "<p>The inspector explains a single weight matrix in four cards. Everything is computed from the weights alone and "
            "describes this tensor, not what the model does; large is not the same as important.</p>\n<ol>\n"
            "<li><strong>What this tensor does.</strong> Which unit a row, a column, a stripe and a band stand for: attention "
            "heads (Elhage et al. 2021), feed-forward key neurons and value vectors (Geva et al. 2021), residual-stream channels, tokens.</li>\n"
            "<li><strong>Spectral health and capacity.</strong> The singular values of the matrix: effective rank (how many "
            "independent directions it really uses), the tail exponent alpha, and how many directions stand above the noise a random "
            "matrix of the same scale would show (Martin and Mahoney 2021). Alpha is an estimate, meant for comparing layers and models "
            "within one family.</li>\n"
            "<li><strong>Structure breakdown.</strong> Weight size per attention head, per feed-forward neuron and per residual channel, "
            "or the outlier channels of a norm gain.</li>\n"
            "<li><strong>Outliers, super-weights and quantization risk.</strong> The largest single weights with their exact "
            "[row, col], pinned on the heatmap; a super-weight candidate in a down projection (Yu et al. 2024); a clipping-risk heuristic "
            "for INT4 and INT8 (Dettmers et al. 2022); and the weight histogram against a bell curve.</li>\n</ol>\n"
            "<p>Confidence labels are the same three as above. Thresholds, formulas and limits are in <code>docs/weight-insights.md</code> "
            "in the repository.</p></section>\n"
        )
        + "<section><h2>Examples</h2>\n" + figs + "\n</section>\n"
        '<noscript>Enable JavaScript for the terrains.</noscript>\n'
        '<script src="/static/terrain.js" defer></script>'
    )
    return _page("Guide - model-viz", body, "guide")
