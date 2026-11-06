"""Server-rendered HTML pages (no JS, no external resources)."""

from __future__ import annotations

import html
import math
from urllib.parse import quote


def _item(e: dict) -> str:
    i = e["id"]
    if e.get("error") is not None:
        return f'<li>{html.escape(i)} <span class="unreadable">(unreadable: {html.escape(str(e["error"]))})</span></li>'
    return f'<li><a href="/view/{quote(i, safe="")}">{html.escape(i)}</a></li>'


def render_index(entries: list[dict]) -> str:
    """Render the index page; entries are dicts with "id" and optional "error".

    Errored entries are shown as non-link text marked unreadable.
    """
    if entries:
        body = "<ul>\n" + "\n".join(_item(e) for e in entries) + "\n</ul>"
    else:
        body = "<p>No models found.</p>"
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        "<title>model-viz</title>\n</head>\n<body>\n"
        "<h1>model-viz</h1>\n"
        "<p>This page lists the models served by this instance, as reported by "
        "/api/models. Follow a link to see the tensors of a model.</p>\n"
        f"{body}\n</body>\n</html>\n"
    )


def _page(title: str, body: str) -> str:
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{html.escape(title)}</title>\n</head>\n<body>\n"
        f"{body}\n</body>\n</html>\n"
    )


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


def render_model(model_id: str, rows: list[dict]) -> str:
    """Render the page for one model: stats and a rendered image per tensor."""
    e = html.escape
    parts = [f"<h1>{e(model_id)}</h1>", '<p><a href="/view">Back to models</a></p>']
    if not rows:
        parts.append("<p>No tensors.</p>")
    for r in rows:
        name = str(r.get("name", ""))
        shape = r.get("shape") or []
        shape_s = "×".join(str(d) for d in shape) if shape else "scalar"
        src = f"/api/models/{quote(model_id, safe='')}/render.png?tensor={quote(name, safe='')}"
        cols = ("mean", "std", "l2_norm", "zero_fraction", "nonfinite_count")
        head = "".join(f"<th>{c}</th>" for c in ("name", "dtype", "shape") + cols)
        cells = [e(name), e(str(r.get("dtype", ""))), e(shape_s)] + [_fmt(r.get(c)) for c in cols]
        parts.append(
            f"<section>\n<table>\n<tr>{head}</tr>\n<tr>{''.join(f'<td>{c}</td>' for c in cells)}</tr>\n</table>\n"
            f'<img src="{src}" alt="{e(name)}" loading="lazy">\n</section>'
        )
    return _page(f"{model_id} - model-viz", "\n".join(parts))
