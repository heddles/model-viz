"""Correlate per-model weight descriptors with benchmark scores."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from model_viz.readers import read_gguf, read_safetensors

MAX_BENCH_BYTES = 1_000_000


def load_benchmarks(models_dir: Path) -> dict[str, dict[str, float]]:
    """Read models_dir/benchmarks.json; any problem yields {} or drops the bad entries."""
    p = Path(models_dir) / "benchmarks.json"
    try:
        if p.stat().st_size > MAX_BENCH_BYTES:
            return {}
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, dict[str, float]] = {}
    for model, scores in data.items():
        if not isinstance(scores, dict):
            continue
        good = {}
        for k, v in scores.items():
            if type(v) not in (int, float):
                continue
            try:
                fv = float(v)
            except OverflowError:
                continue
            if math.isfinite(fv):
                good[k] = fv
        if good:
            out[model] = good
    return out


DESCRIPTORS: tuple[str, ...] = ("std", "l2_norm", "zero_fraction")


def descriptors(path: Path) -> dict[str, float]:
    """Mean of each DESCRIPTORS stat over tensors, one streaming pass.

    {} if unreadable or empty; a key is omitted if its mean is non-finite."""
    totals = dict.fromkeys(DESCRIPTORS, 0.0)
    count = 0
    try:
        for row in (read_gguf if path.suffix == ".gguf" else read_safetensors)(path):
            vals = [float(row[k]) for k in DESCRIPTORS]
            for k, v in zip(DESCRIPTORS, vals):
                totals[k] += v
            count += 1
    except (ValueError, OSError, TypeError, KeyError, OverflowError):
        return {}
    if count == 0:
        return {}
    out = {}
    for k, t in totals.items():
        m = t / count
        if math.isfinite(m):
            out[k] = m
    return out


def std_descriptor(path: Path) -> float | None:
    """Mean of per-tensor std, streamed; None if unreadable or empty."""
    return descriptors(path).get("std")


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 2 or len(x) != len(y):
        return None
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    if np.all(a == a[0]) or np.all(b == b[0]):
        return None
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float(a @ a) * float(b @ b))
    if den == 0 or not math.isfinite(den):
        return None
    return float(min(1.0, max(-1.0, float(a @ b) / den)))


def _rank(v: Sequence[float]) -> list[float]:
    a = np.asarray(v, dtype=float)
    order = np.argsort(a, kind="stable")
    ranks = [0.0] * len(a)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and a[order[j + 1]] == a[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[int(order[k])] = avg
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 2 or len(x) != len(y):
        return None
    return pearson(_rank(x), _rank(y))


def correlations(models: Iterable[Path], benchmarks: dict[str, dict[str, float]]) -> list[dict]:
    paths: dict[str, Path] = {}
    for p in sorted(models, key=lambda q: q.name):
        if p.stem in benchmarks:
            paths.setdefault(p.stem, p)
    desc: dict[str, dict[str, float]] = {}
    for stem, p in paths.items():
        d = descriptors(p)
        if d:
            desc[stem] = d
    rows = []
    for dname in DESCRIPTORS:
        names = sorted({b for s in desc if dname in desc[s] for b in benchmarks[s]})
        for b in names:
            stems = [s for s in sorted(desc) if dname in desc[s] and b in benchmarks[s]]
            if len(stems) < 3:
                continue
            xs = [desc[s][dname] for s in stems]
            ys = [benchmarks[s][b] for s in stems]
            rows.append({
                "descriptor": dname,
                "benchmark": b,
                "pearson": pearson(xs, ys),
                "spearman": spearman(xs, ys),
                "n": len(stems),
            })
    return rows
