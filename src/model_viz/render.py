"""Deterministic PNG rasterizer for tensor points (numpy plus stdlib zlib/struct)."""

from __future__ import annotations

import struct
import zlib

import numpy as np

SIZE = 64
BACKGROUND = (255, 255, 255)
OUTLIER_Z = 0.45
_SIG = b"\x89PNG\r\n\x1a\n"


def _chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def render_png(points: list[list[float]]) -> bytes:
    """Rasterize [x, y, z] points (x,y in [0,1], z in [-1,1]) to a 64x64 RGB PNG.

    Largest |z| wins a pixel; ties go to the later point. Output is byte-deterministic.
    """
    img = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
    img[:, :] = BACKGROUND
    if len(points):
        p = np.nan_to_num(np.asarray(points, dtype=np.float64).reshape(-1, 3), nan=0.0, posinf=1.0, neginf=-1.0)
        px = np.clip(np.rint(p[:, 0] * (SIZE - 1)), 0, SIZE - 1).astype(np.int64)
        py = np.clip(np.rint(p[:, 1] * (SIZE - 1)), 0, SIZE - 1).astype(np.int64)
        t = (np.clip(p[:, 2], -1.0, 1.0) + 1.0) / 2.0  # 0 = blue, 1 = red
        r = np.rint(255 * t).astype(np.uint8)
        b = np.rint(255 * (1.0 - t)).astype(np.uint8)
        col = np.stack([r, np.zeros_like(r), b], axis=1)
        z = np.clip(p[:, 2], -1.0, 1.0)
        key = np.abs(z)
        # outliers (fixed absolute threshold) are splatted over a 3x3 block so they stay visible
        big = np.nonzero(key >= OUTLIER_Z)[0]
        if big.size:
            offs = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]
            sx = np.concatenate([px[big] + dx for dx, _ in offs])
            sy = np.concatenate([py[big] + dy for _, dy in offs])
            ok = (sx >= 0) & (sx < SIZE) & (sy >= 0) & (sy < SIZE)
            idx = np.tile(big, len(offs))[ok]
            px, py = np.concatenate([px, sx[ok]]), np.concatenate([py, sy[ok]])
            col = np.concatenate([col, col[idx]])
            key = np.concatenate([key, key[idx] * 0.999])  # neighbours lose to real centres
        # largest |z| wins each pixel; ties go to the later point
        order = np.lexsort((np.arange(len(px)), key))
        img[px[order], py[order]] = col[order]
    raw = b"".join(b"\x00" + img[row].tobytes() for row in range(SIZE))
    ihdr = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    return _SIG + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, 9)) + _chunk(b"IEND", b"")
