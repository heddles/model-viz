"""Correlate per-model weight descriptors with benchmark scores."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from model_viz.fingerprint import model_fingerprint
from model_viz.readers import read_gguf, read_kurtosis, read_safetensors
from model_viz.sharded import model_stem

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


DESCRIPTORS: tuple[str, ...] = ("std", "l2_norm", "zero_fraction", "kurtosis")


def _model_summary(path: Path) -> tuple[dict[str, float], int]:
    """(descriptors, total parameter count); ({}, 0) if unreadable or empty."""
    stat_keys = [k for k in DESCRIPTORS if k != "kurtosis"]
    totals = dict.fromkeys(stat_keys, 0.0)
    count = 0
    params = 0
    kurt = 0.0
    kcount = 0
    try:
        for row in (read_gguf if path.suffix == ".gguf" else read_safetensors)(path):
            if row.get("error"):
                continue
            vals = [float(row[k]) for k in stat_keys]
            for k, v in zip(stat_keys, vals):
                totals[k] += v
            count += 1
        for shape, kv in read_kurtosis(path):
            params += math.prod(shape)
            if math.isfinite(kv):
                kurt += kv
                kcount += 1
    except (ValueError, OSError, TypeError, KeyError, OverflowError):
        return {}, 0
    if count == 0:
        return {}, 0
    out = {}
    for k, t in totals.items():
        m = t / count
        if math.isfinite(m):
            out[k] = m
    if kcount:
        m = kurt / kcount
        if math.isfinite(m):
            out["kurtosis"] = m
    return {k: out[k] for k in DESCRIPTORS if k in out}, params


def descriptors(path: Path) -> dict[str, float]:
    """Mean of each DESCRIPTORS stat over tensors, streamed.

    {} if unreadable or empty; a key is omitted if its mean is non-finite."""
    return _model_summary(path)[0]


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


def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_pvalue(r: float | None, n: int) -> float | None:
    """Two-sided p-value of a Pearson r from n pairs (t-test, n-2 df); None if n<3."""
    if r is None or n < 3 or not math.isfinite(r):
        return None
    if abs(r) >= 1.0:
        return 0.0
    df = n - 2
    t2 = r * r * df / (1.0 - r * r)
    return float(min(1.0, max(0.0, _betainc(df / 2.0, 0.5, df / (df + t2)))))


def bh_qvalues(p: Sequence[float | None]) -> list[float | None]:
    """Benjamini-Hochberg adjusted p-values; None entries stay None and are not counted."""
    idx = sorted((i for i, v in enumerate(p) if v is not None), key=lambda i: p[i])  # type: ignore[arg-type,return-value]
    m = len(idx)
    out: list[float | None] = [None] * len(p)
    run = 1.0
    for rank in range(m, 0, -1):
        i = idx[rank - 1]
        run = min(run, float(p[i]) * m / rank)  # type: ignore[arg-type]
        out[i] = run
    return out


def partial_pearson(x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> float | None:
    """Pearson of x and y after regressing each on z; None if n<5 or degenerate."""
    n = len(x)
    if n < 5 or len(y) != n or len(z) != n:
        return None
    a, b, c = (np.asarray(v, dtype=float) for v in (x, y, z))
    if np.all(c == c[0]):
        return None
    design = np.column_stack([np.ones(n), c])
    res = []
    for v in (a, b):
        coef = np.linalg.lstsq(design, v, rcond=None)[0]
        r = v - design @ coef
        scale = max(float(np.abs(v).max()), 1e-300)
        if float(r.std()) <= 1e-12 * scale:
            return None
        res.append(r)
    return pearson(res[0], res[1])


def ids_for_paths(files: Iterable[Path], root: Path | None = None) -> dict[str, Path]:
    """id -> file.

    Files directly in ``root`` (all files when ``root`` is None): the stem if unique among them and not
    equal to any file name, else the full name. A file in a subdirectory of ``root`` (one model per
    directory, as Hugging Face lays them out) is the directory name when it is alone there, else
    ``dir~stem``; a clash with an earlier id appends ``~2``, ``~3``... Ids are never used to build paths."""
    files = list(files)
    top = [p for p in files if root is None or p.parent == root]
    sub = [p for p in files if root is not None and p.parent != root]
    names = {p.name for p in top}
    counts: dict[str, int] = {}
    for p in top:
        counts[model_stem(p)] = counts.get(model_stem(p), 0) + 1
    ids = {(model_stem(p) if counts[model_stem(p)] == 1 and model_stem(p) not in names else p.name): p for p in top}
    taken = set(ids) | names
    by_dir: dict[Path, list[Path]] = {}
    for p in sub:
        by_dir.setdefault(p.parent, []).append(p)
    for d in sorted(by_dir, key=lambda q: q.name):
        group = sorted(by_dir[d], key=lambda q: q.name)
        for p in group:
            base = d.name if len(group) == 1 else f"{d.name}~{model_stem(p)}"
            cand, n = base, 2
            while cand in taken:
                cand, n = f"{base}~{n}", n + 1
            ids[cand] = p
            taken.add(cand)
    return ids


def correlations(models: Iterable[Path], benchmarks: dict[str, dict[str, float]], root: Path | None = None) -> list[dict]:
    ids = ids_for_paths(sorted(models, key=lambda q: q.name), root)
    paths = {i: p for i, p in ids.items() if i in benchmarks}
    desc: dict[str, dict[str, float]] = {}
    params: dict[str, int] = {}
    for stem, p in paths.items():
        d, npar = _model_summary(p)
        if d:
            desc[stem] = d
            params[stem] = npar
    rows = []
    for dname in DESCRIPTORS:
        names = sorted({b for s in desc if dname in desc[s] for b in benchmarks[s]})
        for b in names:
            stems = [s for s in sorted(desc) if dname in desc[s] and b in benchmarks[s]]
            if len(stems) < 3:
                continue
            xs = [desc[s][dname] for s in stems]
            ys = [benchmarks[s][b] for s in stems]
            zs = [math.log10(params[s]) if params[s] > 0 else math.nan for s in stems]
            r = pearson(xs, ys)
            rows.append({
                "descriptor": dname,
                "benchmark": b,
                "pearson": r,
                "spearman": spearman(xs, ys),
                "n": len(stems),
                "p_value": t_pvalue(r, len(stems)),
                "q_value": None,
                "partial_pearson": None if not all(map(math.isfinite, zs)) else partial_pearson(xs, ys, zs),
                "unreliable": len(stems) < 10,
            })
    for row, q in zip(rows, bh_qvalues([row["p_value"] for row in rows])):
        row["q_value"] = q
    return rows


MANTEL_PERMUTATIONS = 9999
MANTEL_SEED = 0
MANTEL_METRIC = {
    "shape": "euclidean distance between model_fingerprint(path)['vector']",
    "benchmark": "absolute difference of the benchmark score",
}


def mantel_test(dx: np.ndarray, dy: np.ndarray, permutations: int = MANTEL_PERMUTATIONS,
                seed: int = MANTEL_SEED) -> tuple[float | None, float | None]:
    """One-sided Mantel test; (r, p) or (None, None) if n<3 or a matrix is constant."""
    dx = np.asarray(dx, float)
    dy = np.asarray(dy, float)
    n = dx.shape[0]
    if n < 3 or dx.shape != (n, n) or dy.shape != (n, n):
        return None, None
    iu = np.triu_indices(n, 1)
    r = pearson(dx[iu].tolist(), dy[iu].tolist())
    if r is None or not math.isfinite(r):
        return None, None
    r = max(-1.0, min(1.0, r))
    yv = dy[iu] - dy[iu].mean()
    yn = float(np.sqrt((yv * yv).sum()))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(permutations):
        perm = rng.permutation(n)
        xv = dx[perm][:, perm][iu]
        xv = xv - xv.mean()
        xn = float(np.sqrt((xv * xv).sum()))
        if xn == 0 or yn == 0:
            continue
        if float((xv * yv).sum()) / (xn * yn) >= r - 1e-12:
            count += 1
    return float(r), (1 + count) / (1 + permutations)


MANTEL_MIN_MODELS = 4


def mantel_rows(models: Iterable[Path], benchmarks: dict[str, dict[str, float]], root: Path | None = None) -> list[dict]:
    ids = ids_for_paths(sorted(models, key=lambda q: q.name), root)
    vecs: dict[str, np.ndarray] = {}
    for stem, p in ids.items():
        if stem not in benchmarks or not benchmarks[stem]:
            continue
        try:
            v = np.asarray(model_fingerprint(p)["vector"], float)
        except (ValueError, OSError, TypeError, KeyError, OverflowError):
            continue
        if v.ndim != 1 or not np.all(np.isfinite(v)):
            continue
        if vecs and v.shape != next(iter(vecs.values())).shape:
            continue
        vecs[stem] = v
    names = sorted({b for s in vecs for b in benchmarks[s]})
    rows = []
    for b in names:
        stems = sorted(s for s in vecs if b in benchmarks[s])
        k = len(stems)
        if k < MANTEL_MIN_MODELS:
            continue
        row = {"benchmark": b, "r": None, "p_value": None, "permutations": 0, "n": k,
               "n_models": k, "unreliable": True, "metric": MANTEL_METRIC, "reason": None}
        V = np.stack([vecs[s] for s in stems])
        y = np.array([benchmarks[s][b] for s in stems], float)
        dx = np.linalg.norm(V[:, None] - V[None], axis=2)
        dy = np.abs(y[:, None] - y[None])
        r, p = mantel_test(dx, dy)
        row["permutations"] = MANTEL_PERMUTATIONS
        row["unreliable"] = k < 10
        if r is None:
            row["reason"] = "constant distances"
        else:
            row["r"], row["p_value"] = r, p
        rows.append(row)
    return rows
