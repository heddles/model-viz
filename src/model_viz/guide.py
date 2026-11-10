"""Deterministic example terrains for the /guide page (no files or models needed)."""

from __future__ import annotations

import math

from model_viz.terrain import TERRAIN_VERSION, terrain_summary

EXAMPLES = ("smooth", "ridge", "step")
_LAYERS = 12
_BINS = 16
_HIDDEN = 64


def guide_example(name: str) -> dict:
    if name not in EXAMPLES:
        raise KeyError(name)
    heights = []
    for i in range(_LAYERS):
        row = []
        for j in range(_BINS):
            h = -1.7 + 0.02 * math.sin(0.7 * i + 0.9 * j)
            if name == "ridge":
                h += {10: 0.5, 9: 0.25, 11: 0.25}.get(j, 0.0)
            elif name == "step" and i >= _LAYERS // 2:
                h += 0.4
            row.append(float(h))
        heights.append(row)
    layers = list(range(_LAYERS))
    return {"version": TERRAIN_VERSION, "hidden": _HIDDEN, "bins": _BINS, "layers": layers,
            "heights": heights, "norms": [None] * _LAYERS, "summary": terrain_summary(heights, layers, _HIDDEN)}
