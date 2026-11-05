"""Correlate per-model weight descriptors with benchmark scores."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from model_viz.readers import read_gguf, read_safetensors

logger = logging.getLogger(__name__)

MAX_BENCH_BYTES = 1_000_000


class BenchmarkResult(NamedTuple):
    data: dict[str, dict[str, float]]
    reason: str | None


def read_benchmarks(models_dir: Path) -> BenchmarkResult:
    """Read models_dir/benchmarks.json; reason is set only for file-level problems."""
    p = Path(models_dir) / "benchmarks.json"

    def fail(reason: str, level: int = logging.WARNING) -> BenchmarkResult:
        logger.log(level, "%s: %s", p, reason)
        return BenchmarkResult({}, reason)

    try:
        if p.stat().st_size > MAX_BENCH_BYTES:
            return fail("benchmarks.json too large")
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return fail("benchmarks.json not found", logging.INFO)
    except OSError:
        return fail("benchmarks.json unreadable")
    except (ValueError, RecursionError):
        return fail("benchmarks.json is not valid JSON")
    if not isinstance(data, dict):
        return fail("benchmarks.json top level must be an object")
    out: dict[str, dict[str, float]] = {}
    skipped = 0
    for model, scores in data.items():
        if not isinstance(scores, dict):
            skipped += 1
            continue
        good = {}
        for k, v in scores.items():
            if type(v) not in (int, float):
                skipped += 1
                continue
            try:
                fv = float(v)
            except OverflowError:
                skipped += 1
                continue
            if math.isfinite(fv):
                good[k] = fv
            else:
                skipped += 1
        if good:
            out[model] = good
    if skipped:
        logger.warning("%s: skipped %d invalid benchmark entries/scores", p, skipped)
    return BenchmarkResult(out, None)


def load_benchmarks(models_dir: Path) -> dict[str, dict[str, float]]:
    return read_benchmarks(models_dir).data


def std_descriptor(path: Path) -> float | None:
    """Mean of per-tensor std, streamed; None if unreadable or empty."""
    total, count = 0.0, 0
    try:
        for row in (read_gguf if path.suffix == ".gguf" else read_safetensors)(path):
            total += float(row["std"])
            count += 1
    except (ValueError, OSError, TypeError, KeyError, OverflowError):
        return None
    if count == 0:
        return None
    mean = total / count
    return mean if math.isfinite(mean) else None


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
    desc: dict[str, float] = {}
    for stem, p in paths.items():
        d = std_descriptor(p)
        if d is not None:
            desc[stem] = d
    names = sorted({b for s in desc for b in benchmarks[s]})
    rows = []
    for b in names:
        stems = [s for s in sorted(desc) if b in benchmarks[s]]
        if len(stems) < 3:
            continue
        xs = [desc[s] for s in stems]
        ys = [benchmarks[s][b] for s in stems]
        rows.append({
            "descriptor": "std",
            "benchmark": b,
            "pearson": pearson(xs, ys),
            "spearman": spearman(xs, ys),
            "n": len(stems),
        })
    return rows
