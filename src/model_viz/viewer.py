"""Server-rendered HTML pages (no JS, no external resources)."""

from __future__ import annotations

import html
from urllib.parse import quote


def _item(e: dict) -> str:
    i = e["id"]
    if e.get("error") is not None:
        return f'<li>{html.escape(i)} <span class="unreadable">(unreadable: {html.escape(str(e["error"]))})</span></li>'
    return f'<li><a href="/api/models/{quote(i, safe="")}/tensors">{html.escape(i)}</a></li>'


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
