"""Deterministic 3-D point sketch of each tensor, streamed one tensor at a time."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from model_viz.readers import read_values

MAX_POINTS = 256
BIG = 1e30


def tensor_points(shape: tuple[int, ...], values: Any) -> list[list[float]]:
    """Up to MAX_POINTS finite [x, y, z] points; x,y in [0,1], z in [-1,1]."""
    if not hasattr(values, "take"):
        values = np.asarray(values)
    if isinstance(values, np.ndarray):
        values = values.reshape(-1)  # a view for contiguous arrays; fancy indexing copies only idx
        gather = values.__getitem__
    else:
        gather = values.take
    n = int(values.size)
    if n == 0:
        return [[0.0, 0.0, 0.0]]
    k = min(n, MAX_POINTS)
    idx = np.linspace(0, n - 1, k).astype(np.int64)
    s_vals = np.clip(np.nan_to_num(np.asarray(gather(idx)).astype(np.float64), nan=0.0, posinf=BIG, neginf=-BIG), -BIG, BIG)
    z = np.sign(s_vals) * np.log1p(np.abs(s_vals)) / np.log1p(BIG)  # absolute magnitude
    rows = shape[0] if shape and shape[0] > 0 else 1
    cols = max(n // rows, 1)
    x = (idx // cols) / max(rows - 1, 1)
    y = (idx % cols) / max(cols - 1, 1)
    arr = np.stack([x, y, z], axis=1).astype(np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    return [[float(a), float(b), float(c)] for a, b, c in arr]


def model_shape(path: str | os.PathLike[str]) -> dict[str, Any]:
    tensors = []
    for name, shape, values in read_values(path):
        tensors.append({"name": name, "points": tensor_points(shape, values)})
    return {"tensors": tensors}
