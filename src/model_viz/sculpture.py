"""Sculpture: one 3D mesh per model, built only from its fingerprint entries."""
from __future__ import annotations

import math

import numpy as np

PARTS = ("attn_q", "attn_k", "attn_v", "attn_o", "ffn_gate", "ffn_up", "ffn_down", "norm")
S = 16
R_MAX, R_MIN = 8, 2
D = 1.5
DZ = 1.0
SPAN = 0.9
MAX_VERTS = 200_000
MAX_FACES = 400_000
BASE_R, K_R, R_LO, R_HI = 0.08, 0.06, 0.02, 0.55
TEXTURE = 0.25
NEUTRAL = (0.5, 0.5, 0.5)
RAMP = ((0.1, 0.2, 0.8), (0.95, 0.85, 0.2), (0.85, 0.1, 0.1))


def _fin(x) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return 0.0
    return x if math.isfinite(x) else 0.0


def _agg(entries: list[dict]) -> dict | None:
    if not entries:
        return None
    logs = [math.log10(max(_fin(e["descriptors"].get("rms")), 1e-8)) for e in entries]
    kurt = [_fin(e["descriptors"].get("kurtosis")) for e in entries]
    profs = [np.array([_fin(v) for v in e.get("profile") or []], dtype=float) for e in entries]
    profs = [p for p in profs if p.size == 32]
    prof = np.mean(profs, axis=0) if profs else np.zeros(32)
    return {"log": float(np.mean(logs)), "kurt": float(np.mean(kurt)), "profile": prof}


def _color(kurt: float) -> tuple[float, float, float]:
    t = min(1.0, max(0.0, math.log1p(max(kurt, 0.0)) / math.log1p(64)))
    u = t * 2
    a, b = (RAMP[0], RAMP[1]) if u <= 1 else (RAMP[1], RAMP[2])
    f = u if u <= 1 else u - 1
    return tuple(min(1.0, max(0.0, a[c] + (b[c] - a[c]) * f)) for c in range(3))


def _tube(agg, angle: float, dist: float, z0: float, R: int):
    """Return (vertices (R*S,3), color) for one part."""
    i = np.repeat(np.arange(R), S)
    j = np.tile(np.arange(S), R)
    if agg is None:
        r, color, factor = R_LO, NEUTRAL, np.ones(R * S)
    else:
        r = min(R_HI, max(R_LO, BASE_R + K_R * abs(agg["log"])))
        color = _color(agg["kurt"])
        p = agg["profile"]
        m = float(np.mean(p))
        b = (i * S + j) * 32 // (R * S)
        rel = p[b] / m - 1.0 if m > 0 else np.zeros(R * S)
        factor = 1.0 + TEXTURE * np.clip(rel, -1.0, 2.0)
    ring = np.sin(np.pi * (i + 0.5) / R)
    rad = r * ring * factor
    th = 2 * np.pi * j / S
    x = dist * math.cos(angle) + rad * np.cos(th)
    y = dist * math.sin(angle) + rad * np.sin(th)
    z = z0 + SPAN * (i + 0.5) / R
    return np.stack([x, y, z], axis=1), color


def _faces(base: int, R: int) -> list[list[int]]:
    out = []
    for i in range(R - 1):
        for j in range(S):
            j2 = (j + 1) % S
            a, b = base + i * S + j, base + i * S + j2
            c, d = base + (i + 1) * S + j2, base + (i + 1) * S + j
            out += [[a, b, c], [a, c, d]]
    return out


def build_sculpture(fp: dict) -> dict:
    entries = [e for e in fp.get("tensors", []) if isinstance(e, dict)]
    by: dict[tuple, list[dict]] = {}
    for e in entries:
        by.setdefault((e.get("layer"), e.get("role")), []).append(e)
    idx = sorted({e["layer"] for e in entries if isinstance(e.get("layer"), int) and e["layer"] >= 0})
    L = len(idx)
    gmap = {n: by[(None, n)] for n in ("embed", "norm", "output") if by.get((None, n))}
    P = len(PARTS) * L + len(gmap)
    R = next((r for r in range(R_MAX, R_MIN - 1, -1) if P * r * S <= MAX_VERTS), None)
    if R is None:
        raise ValueError("too many layers")
    verts: list[np.ndarray] = []
    colors: list = []
    lov: list[int] = []
    faces: list[list[int]] = []
    n = 0

    def add(agg, angle, dist, z0, layer):
        nonlocal n
        v, c = _tube(agg, angle, dist, z0, R)
        verts.append(v)
        colors.extend([c] * len(v))
        lov.extend([layer] * len(v))
        faces.extend(_faces(n, R))
        n += len(v)

    gz = {"embed": -DZ, "norm": L * DZ, "output": (L + 1) * DZ}
    if "embed" in gmap:
        add(_agg(gmap["embed"]), 0.0, 0.0, gz["embed"], -1)
    for rank, li in enumerate(idx):
        for p, role in enumerate(PARTS):
            add(_agg(by.get((li, role), [])), 2 * math.pi * p / len(PARTS), D, rank * DZ, li)
    for name in ("norm", "output"):
        if name in gmap:
            add(_agg(gmap[name]), 0.0, 0.0, gz[name], -1)
    assert n <= MAX_VERTS and len(faces) <= MAX_FACES
    vs = np.round(np.concatenate(verts), 6).tolist() if verts else []
    cs = [[round(x, 6) for x in c] for c in colors]
    return {"layers": L, "vertices": vs, "faces": faces, "colors": cs, "layer_of_vertex": lov}
