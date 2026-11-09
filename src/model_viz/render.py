"""Deterministic PNG rasterizer: tensor points drawn as a shaded height-field (numpy + zlib)."""

from __future__ import annotations

import struct
import zlib
from itertools import product

import numpy as np

SIZE = 256
MARGIN = 16
PLOT = SIZE - 2 * MARGIN
BACKGROUND = (255, 255, 255)
ZFLOOR = 0.01
RELIEF = 24.0
CAP = 245
_SIG = b"\x89PNG\r\n\x1a\n"
_STOPS = np.array(
    [[20, 30, 120], [40, 190, 220], [245, 240, 170], [240, 140, 40], [140, 20, 20]], dtype=np.float64
)
_LIGHT = np.array([-0.5, -0.5, 0.7]) / np.linalg.norm([-0.5, -0.5, 0.7])


def _chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def _points(points) -> np.ndarray:
    if len(points) == 0:
        return np.empty((0, 3))
    try:
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    except (ValueError, TypeError):
        return np.empty((0, 3))
    p = p[np.isfinite(p).all(axis=1)]
    p = p.copy()
    p[:, :2] = np.clip(p[:, :2], 0.0, 1.0)
    p[:, 2] = np.clip(p[:, 2], -1.0, 1.0)
    return p


def _grid(p: np.ndarray):
    """Rebuild a (rows, cols) z grid from unique x/y; None if not grid-like or empty."""
    if len(p) == 0:
        return None
    xs, ix = np.unique(p[:, 0], return_inverse=True)
    ys, iy = np.unique(p[:, 1], return_inverse=True)
    if len(xs) * len(ys) > 4 * len(p) + 1024:
        return None
    z = np.full((len(xs), len(ys)), np.nan)
    z[ix.reshape(-1), iy.reshape(-1)] = p[:, 2]
    miss = np.isnan(z)
    if miss.any():
        z[miss] = z[~miss].mean()
    return z


def _scale(z: np.ndarray) -> float:
    return float(max(np.abs(z).max(), ZFLOOR))


def _cmap(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    k = np.linspace(0.0, 1.0, len(_STOPS))
    return np.stack([np.interp(t, k, _STOPS[:, c]) for c in range(3)], axis=-1)


def _axis(n: int, m: int):
    if n == 1:
        return np.zeros(m, dtype=np.int64), np.zeros(m, dtype=np.int64), np.zeros(m)
    pos = np.linspace(0.0, n - 1, m)
    i0 = np.minimum(np.floor(pos).astype(np.int64), n - 2)
    return i0, i0 + 1, pos - i0


def _resample(z: np.ndarray, h: int, w: int) -> np.ndarray:
    r0, r1, fr = _axis(z.shape[0], h)
    c0, c1, fc = _axis(z.shape[1], w)
    fr, fc = fr[:, None], fc[None, :]
    top = z[r0][:, c0] * (1 - fc) + z[r0][:, c1] * fc
    bot = z[r1][:, c0] * (1 - fc) + z[r1][:, c1] * fc
    return top * (1 - fr) + bot * fr


def _surface(z: np.ndarray) -> np.ndarray:
    s = _scale(z)
    u = _resample(z, PLOT, PLOT)
    base = _cmap((u / s + 1.0) / 2.0)
    gy, gx = np.gradient(u / s * RELIEF)
    n = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    shade = 0.55 + 0.45 * np.clip(n @ _LIGHT, 0.0, 1.0)
    return np.clip(np.rint(base * shade[..., None]), 0, CAP).astype(np.uint8)


def _ribbon(img: np.ndarray, v: np.ndarray) -> None:
    idx = np.minimum((np.arange(PLOT) * len(v)) // PLOT, len(v) - 1)
    t = v[idx] / _scale(v)
    c = SIZE // 2 - np.rint(t * (PLOT // 2 - 16)).astype(np.int64)
    rows = np.arange(SIZE)[:, None]
    lo = c[None, :] - 8
    mask = (rows >= lo) & (rows < c[None, :] + 8)
    ramp = 1.0 - 0.3 * np.clip((rows - lo) / 15.0, 0.0, 1.0)
    col = _cmap((t + 1.0) / 2.0)[None, :, :] * ramp[..., None]
    col = np.clip(np.rint(col), 0, CAP).astype(np.uint8)
    region = img[:, MARGIN : MARGIN + PLOT]
    region[mask] = col[mask]


def _scatter(img: np.ndarray, p: np.ndarray) -> None:
    px = np.rint(p[:, 0] * (PLOT - 1)).astype(np.int64) + MARGIN
    py = np.rint(p[:, 1] * (PLOT - 1)).astype(np.int64) + MARGIN
    s = _scale(p[:, 2])
    col = np.clip(np.rint(_cmap((p[:, 2] / s + 1.0) / 2.0)), 0, CAP).astype(np.uint8)
    for dx, dy in product((-1, 0, 1), (-1, 0, 1)):
        img[np.clip(px + dx, 0, SIZE - 1), np.clip(py + dy, 0, SIZE - 1)] = col


def render_png(points: list[list[float]]) -> bytes:
    """Rasterize [x, y, z] points (x,y in [0,1], z in [-1,1]) to a 256x256 RGB PNG.

    Grid-like points become a filled, shaded height-field; 1-D data a shaded ribbon.
    Output is byte-deterministic.
    """
    img = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
    img[:, :] = BACKGROUND
    p = _points(points)
    z = _grid(p)
    if z is None:
        if len(p):
            _scatter(img, p)
    elif z.shape[0] == 1 or z.shape[1] == 1:
        _ribbon(img, z.reshape(-1))
    else:
        img[MARGIN : MARGIN + PLOT, MARGIN : MARGIN + PLOT] = _surface(z)
    raw = np.concatenate([np.zeros((SIZE, 1), np.uint8), img.reshape(SIZE, SIZE * 3)], axis=1).tobytes()
    ihdr = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    return _SIG + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, 9)) + _chunk(b"IEND", b"")
