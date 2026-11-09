"""Deterministic 3-D point sketch of each tensor, streamed one tensor at a time."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from model_viz.readers import count_nonfinite, read_values

MAX_POINTS = 16384
GRID = 128
BIG = 1e30
Z_SCALE = 1e-3  # fixed absolute symlog scale (no per-tensor normalisation)
Z_CAP = 1e3


def _grid_indices(rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Evenly spaced row and col indices (unique, ascending), at most MAX_POINTS pairs."""
    nr = min(rows, GRID)
    nc = min(cols, MAX_POINTS // nr)
    nr = min(rows, MAX_POINTS // nc)
    ri = np.linspace(0, rows - 1, nr).round().astype(np.int64)
    ci = np.linspace(0, cols - 1, nc).round().astype(np.int64)
    return ri, ci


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
    rows = shape[0] if len(shape) > 1 and shape[0] > 0 else 1
    cols = max(n // rows, 1)
    if rows * cols != n:
        rows, cols = 1, n
    ri, ci = _grid_indices(rows, cols)
    idx = (ri[:, None] * cols + ci[None, :]).reshape(-1)
    bad = count_nonfinite(values)
    s_vals = np.asarray(gather(idx)).astype(np.float64)
    xs = np.repeat(ri, ci.size) / max(rows - 1, 1)
    ys = np.tile(ci, ri.size) / max(cols - 1, 1)
    keep = np.isfinite(s_vals)
    if not keep.all():
        xs, ys, s_vals = xs[keep], ys[keep], s_vals[keep]
    if s_vals.size == 0:
        return [[0.0, 0.0, 0.0]], bad
    s_vals = np.clip(s_vals, -BIG, BIG)
    z = np.sign(s_vals) * np.log1p(np.minimum(np.abs(s_vals), Z_CAP) / Z_SCALE) / np.log1p(Z_CAP / Z_SCALE)
    x, y = xs, ys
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
