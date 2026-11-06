"""Deterministic 3-D point sketch of each tensor, streamed one tensor at a time."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from model_viz.readers import count_nonfinite, read_values

MAX_POINTS = 256
BIG = 1e30


def sample_tensor(shape: tuple[int, ...], values: Any) -> tuple[list[list[float]], int]:
    """(points, nonfinite_count). Up to MAX_POINTS finite [x, y, z] points; x,y in
    [0,1], z in [-1,1]. nonfinite_count covers the whole tensor. Sampled indices
    whose value is NaN/inf are dropped (x,y keep the original index), so non-finite
    values never influence a coordinate; if none remain, returns [[0,0,0]]."""
    if not hasattr(values, "take"):
        values = np.asarray(values)
    if isinstance(values, np.ndarray):
        values = values.reshape(-1)  # a view for contiguous arrays; fancy indexing copies only idx
        gather = values.__getitem__
    else:
        gather = values.take
    n = int(values.size)
    if n == 0:
        return [[0.0, 0.0, 0.0]], 0
    k = min(n, MAX_POINTS)
    idx = np.linspace(0, n - 1, k).astype(np.int64)
    bad = count_nonfinite(values)
    s_vals = np.asarray(gather(idx)).astype(np.float64)
    keep = np.isfinite(s_vals)
    if not keep.all():
        idx, s_vals = idx[keep], s_vals[keep]
    if idx.size == 0:
        return [[0.0, 0.0, 0.0]], bad
    s_vals = np.clip(s_vals, -BIG, BIG)
    z = np.sign(s_vals) * np.log1p(np.abs(s_vals)) / np.log1p(BIG)  # absolute magnitude
    rows = shape[0] if shape and shape[0] > 0 else 1
    cols = max(n // rows, 1)
    x = (idx // cols) / max(rows - 1, 1)
    y = (idx % cols) / max(cols - 1, 1)
    arr = np.stack([x, y, z], axis=1).astype(np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    return [[float(a), float(b), float(c)] for a, b, c in arr], bad


def tensor_points(shape: tuple[int, ...], values: Any) -> list[list[float]]:
    return sample_tensor(shape, values)[0]


def tensor_entry(name: str, shape: tuple[int, ...], values: Any) -> dict[str, Any]:
    pts, bad = sample_tensor(shape, values)
    return {"name": name, "points": pts, "nonfinite_count": bad}


def model_shape(path: str | os.PathLike[str]) -> dict[str, Any]:
    tensors = []
    for name, shape, values in read_values(path):
        tensors.append(tensor_entry(name, shape, values))
    return {"tensors": tensors}
