"""Server-rendered HTML pages (no JS, no external resources)."""

from __future__ import annotations

import html
from urllib.parse import quote


def render_index(model_ids: list[str]) -> str:
    """Render the model index page listing each id with a link to its tensors."""
    if model_ids:
        items = "\n".join(
            f'<li><a href="/api/models/{quote(i, safe="")}/tensors">{html.escape(i)}</a></li>'
            for i in model_ids
        )
        body = f"<ul>\n{items}\n</ul>"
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
