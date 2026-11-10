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


BAND = 256


def _surface(z: np.ndarray, ph: int, pw: int) -> np.ndarray:
    """Shaded height-field of size (ph, pw); computed in row bands to bound peak memory."""
    s = _scale(z)
    u = _resample(z, ph, pw)
    out = np.empty((ph, pw, 3), dtype=np.uint8)
    for r0 in range(0, ph, BAND):
        r1 = min(r0 + BAND, ph)
        lo, hi = max(r0 - 1, 0), min(r1 + 1, ph)  # 1-row halo keeps the gradient exact
        band = u[lo:hi]
        base = _cmap((band[r0 - lo : r1 - lo] / s + 1.0) / 2.0)
        if ph < 2 or pw < 2:
            shade = np.ones(base.shape[:2])
        else:
            gy, gx = np.gradient(band / s * RELIEF)
            gy, gx = gy[r0 - lo : r1 - lo], gx[r0 - lo : r1 - lo]
            n = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
            n /= np.linalg.norm(n, axis=-1, keepdims=True)
            shade = 0.55 + 0.45 * np.clip(n @ _LIGHT, 0.0, 1.0)
        out[r0:r1] = np.clip(np.rint(base * shade[..., None]), 0, CAP).astype(np.uint8)
    return out


def _ribbon(img: np.ndarray, v: np.ndarray, m: int, pw: int, ph: int) -> None:
    height = img.shape[0]
    idx = np.minimum((np.arange(pw) * len(v)) // pw, len(v) - 1)
    t = v[idx] / _scale(v)
    c = height // 2 - np.rint(t * max(ph // 2 - 16, 0)).astype(np.int64)
    rows = np.arange(height)[:, None]
    lo = c[None, :] - 8
    mask = (rows >= lo) & (rows < c[None, :] + 8)
    ramp = 1.0 - 0.3 * np.clip((rows - lo) / 15.0, 0.0, 1.0)
    col = _cmap((t + 1.0) / 2.0)[None, :, :] * ramp[..., None]
    col = np.clip(np.rint(col), 0, CAP).astype(np.uint8)
    region = img[:, m : m + pw]
    region[mask] = col[mask]


def _scatter(img: np.ndarray, p: np.ndarray, m: int, pw: int, ph: int) -> None:
    height, width = img.shape[:2]
    px = np.rint(p[:, 0] * (ph - 1)).astype(np.int64) + m
    py = np.rint(p[:, 1] * (pw - 1)).astype(np.int64) + m
    s = _scale(p[:, 2])
    col = np.clip(np.rint(_cmap((p[:, 2] / s + 1.0) / 2.0)), 0, CAP).astype(np.uint8)
    for dx, dy in product((-1, 0, 1), (-1, 0, 1)):
        img[np.clip(px + dx, 0, height - 1), np.clip(py + dy, 0, width - 1)] = col


def render_png(points: list[list[float]], width: int = SIZE, height: int = SIZE) -> bytes:
    """Rasterize [x, y, z] points (x,y in [0,1], z in [-1,1]) to a width x height RGB PNG.

    Defaults to 256x256. Grid-like points become a filled, shaded height-field; 1-D data a
    shaded ribbon. Output is byte-deterministic for a given size.
    """
    width, height = int(width), int(height)
    if width < 1 or height < 1:
        raise ValueError("width and height must be >= 1")
    m = min(MARGIN, (min(width, height) - 1) // 4)
    pw, ph = width - 2 * m, height - 2 * m
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:, :] = BACKGROUND
    p = _points(points)
    z = _grid(p)
    if z is None:
        if len(p):
            _scatter(img, p, m, pw, ph)
    elif z.shape[0] == 1 or z.shape[1] == 1:
        _ribbon(img, z.reshape(-1), m, pw, ph)
    else:
        img[m : m + ph, m : m + pw] = _surface(z, ph, pw)
    raw = np.concatenate([np.zeros((height, 1), np.uint8), img.reshape(height, width * 3)], axis=1).tobytes()
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    level = 9 if width * height <= SIZE * SIZE else 6
    return _SIG + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, level)) + _chunk(b"IEND", b"")
