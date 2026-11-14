"""Model-wide outlier channel scan: which hidden channels stand out across many tensors.

Streams one tensor at a time (chunked over rows). Readers are 2-D tensors whose input
(last) dimension is the hidden size; writers have the hidden size as output (first)
dimension. Per-channel RMS is divided by the tensor's median channel RMS.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

from model_viz.fingerprint import _read, classify
from model_viz.readers import read_values
from model_viz.terrain import _QK_NORM, terrain_hidden

CHANNELS_VERSION = 1
EXPERTS_PER_LAYER = 4
HIGH_RATIO = 2.0
LOW_RATIO = 0.25
TOP_FRACTION = 0.005
NORM_RATIO = 3.0
MAX_CHANNELS = 24
MAX_EXAMPLES = 6
BY_LAYER_TOP = 5
CHUNK = 2_000_000
_EXPERT = re.compile(r"\.experts\.(\d+)\.")
_ROUTER = re.compile(r"(?:^|\.)(?:mlp|moe|block_sparse_moe|feed_forward)\.(?:gate|router)\.weight$"
                     r"|router\.weight$|ffn_gate_inp\.weight$")
_READ_ROLES = {"attn_q", "attn_k", "attn_v", "ffn_gate", "ffn_up"}
_WRITE_ROLES = {"attn_o", "ffn_down"}


def config_hidden(path) -> int | None:
    """hidden_size from a config.json next to the model, or None."""
    try:
        cfg = json.loads((Path(path).parent / "config.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict):
        return None
    for c in (cfg, cfg.get("text_config")):
        if isinstance(c, dict) and isinstance(c.get("hidden_size"), int) and c["hidden_size"] > 0:
            return c["hidden_size"]
    return None


def _norm_hidden(shapes) -> int:
    c = Counter(s[0] for n, s in shapes if len(s) == 1 and "norm" in n.lower() and s[0] > 1)
    return c.most_common(1)[0][0] if c else 0


def _kind(name: str, shape: tuple[int, ...], hidden: int) -> str | None:
    """reader | writer | norm | embed | None for a tensor."""
    low = name.lower()
    if "scale" in low or 0 in shape:
        return None
    if len(shape) == 1:
        if shape[0] == hidden and "norm" in low and low.endswith(".weight") and not _QK_NORM.search(low):
            return "norm"
        return None
    if len(shape) != 2:
        return None
    _, role = classify(name)
    if role == "embed" and shape[1] == hidden:
        return "embed"
    if role == "output" and shape[1] == hidden:
        return "reader"
    if shape[1] == hidden and (role in _READ_ROLES or _ROUTER.search(low)):
        return "reader"
    if shape[0] == hidden and role in _WRITE_ROLES:
        return "writer"
    return None


def _allowed_experts(shapes) -> dict[int | None, set[int]]:
    seen: dict[int | None, set[int]] = {}
    for n, _ in shapes:
        m = _EXPERT.search(n)
        if m:
            seen.setdefault(classify(n)[0], set()).add(int(m.group(1)))
    return {k: set(sorted(v)[:EXPERTS_PER_LAYER]) for k, v in seen.items()}


def channel_rms(values, shape: tuple[int, ...], axis: int) -> np.ndarray:
    """Per-channel RMS along `axis` (0 or 1) of a 2-D tensor, streamed in row chunks."""
    rows, cols = int(shape[0]), int(shape[1])
    step = max(1, CHUNK // cols)
    if axis == 1:
        acc = np.zeros(cols)
        for r in range(0, rows, step):
            x = _read(values, r * cols, min(rows, r + step) * cols).reshape(-1, cols)
            acc += (x * x).sum(0)
        return np.sqrt(acc / rows)
    out = np.empty(rows)
    for r in range(0, rows, step):
        x = _read(values, r * cols, min(rows, r + step) * cols).reshape(-1, cols)
        out[r:r + x.shape[0]] = np.sqrt((x * x).mean(1))
    return out


def _ratio(v: np.ndarray) -> np.ndarray | None:
    med = float(np.median(v))
    if not math.isfinite(med) or med <= 0:
        return None
    return (v / med).astype(np.float32)


def scan_channels(path, progress: Callable[[float], None] | None = None) -> dict:
    shapes = [(n, tuple(s)) for n, s, _ in read_values(path)]
    hidden = config_hidden(path) or _norm_hidden(shapes) or terrain_hidden(shapes)
    allowed = _allowed_experts(shapes)
    plan = []
    n_expert_skipped = 0
    for n, s in shapes:
        k = _kind(n, s, hidden) if hidden else None
        if k is None:
            continue
        m = _EXPERT.search(n)
        if m and int(m.group(1)) not in allowed.get(classify(n)[0], ()):
            n_expert_skipped += 1
            continue
        plan.append(n)
    wanted = set(plan)
    H = int(hidden)
    k_top = max(1, math.ceil(TOP_FRACTION * H))
    high = np.zeros(H, int)
    low = np.zeros(H, int)
    whigh = np.zeros(H, int)
    nmax = np.zeros(H, np.float32)
    rmax = np.zeros(H, np.float32)
    ratios: list[np.ndarray] = []
    examples: list[list] = [[] for _ in range(H)]
    layer_max: dict[int, np.ndarray] = {}
    counts = {"readers": 0, "writers": 0, "norms": 0}
    embeddings: list[dict] = []

    def note(c: int, name: str, r: float) -> None:
        ex = examples[c]
        ex.append((name, r))
        if len(ex) > 2 * MAX_EXAMPLES:
            ex.sort(key=lambda t: -t[1])
            del ex[MAX_EXAMPLES:]

    done = 0
    if progress:
        progress(0.0)
    for name, shape, values in read_values(path):
        if name not in wanted:
            continue
        shape = tuple(shape)
        kind = _kind(name, shape, H)
        done += 1
        if kind == "norm":
            r = _ratio(np.abs(_read(values, 0, H)))
            if r is not None:
                counts["norms"] += 1
                nmax = np.maximum(nmax, r)
                for c in np.nonzero(r >= NORM_RATIO)[0]:
                    note(int(c), name, float(r[c]))
        elif kind in ("reader", "embed", "writer"):
            r = _ratio(channel_rms(values, shape, 0 if kind == "writer" else 1))
            if r is not None:
                top_mask = np.zeros(H, bool)
                top_mask[np.argpartition(-r, k_top - 1)[:k_top] if k_top < H else slice(None)] = True
                if kind == "reader":
                    counts["readers"] += 1
                    hi = (r >= HIGH_RATIO) & top_mask
                    high += hi
                    low += r <= LOW_RATIO
                    rmax = np.maximum(rmax, r)
                    ratios.append(r)
                    for c in np.nonzero(hi)[0]:
                        note(int(c), name, float(r[c]))
                    layer = classify(name)[0]
                    if layer is not None:
                        layer_max[layer] = np.maximum(layer_max.get(layer, 0), r)
                else:  # writers; the embedding writes the first hidden state
                    counts["writers"] += 1
                    whigh += (r >= HIGH_RATIO) & top_mask
                    if kind == "embed":
                        embeddings.append({"tensor": name, "kind": "embedding"})
        del values
        if progress:
            progress(min(1.0, done / max(1, len(plan))))
    med = np.median(np.stack(ratios), axis=0) if ratios else np.zeros(H, np.float32)
    nr = counts["readers"]
    order = sorted(range(H), key=lambda c: (-int(high[c]), -int(whigh[c]), -float(rmax[c])))
    chans = []
    for c in order:
        if len(chans) >= MAX_CHANNELS:
            break
        if high[c] < 2 and nmax[c] < NORM_RATIO and whigh[c] < 2:
            continue
        ex = sorted(examples[c], key=lambda t: -t[1])[:MAX_EXAMPLES]
        chans.append({"channel": int(c), "high_in": int(high[c]), "low_in": int(low[c]), "readers": nr,
                      "max_ratio": float(rmax[c]), "median_ratio": float(med[c]),
                      "writer_high_in": int(whigh[c]), "norm_ratio": float(nmax[c]),
                      "examples": [[n, round(r, 3)] for n, r in ex]})
    by_layer = []
    for layer in sorted(layer_max):
        v = layer_max[layer]
        idx = np.argsort(-v, kind="stable")[:BY_LAYER_TOP]
        by_layer.append({"layer": int(layer), "top": [[int(i), float(v[i])] for i in idx]})
    if progress:
        progress(1.0)
    return {"version": CHANNELS_VERSION, "hidden_size": H, "tensors_scanned": counts,
            "skipped": {"experts_sampled_per_layer": EXPERTS_PER_LAYER,
                        "expert_tensors_skipped": n_expert_skipped},
            "embeddings": embeddings, "channels": chans, "by_layer": by_layer}


class ChannelJobs:
    """Background single-flight channel scans cached in memory and on disk."""

    def __init__(self, disk, heavy: threading.BoundedSemaphore | None = None, compute=None) -> None:
        self.disk, self.heavy = disk, heavy
        self.compute = compute or scan_channels
        self._lock = threading.Lock()
        self._mem: dict = {}
        self._progress: dict = {}
        self._errors: dict = {}

    def _cached(self, key):
        r = self._mem.get(key)
        if r is None:
            r = self.disk.get("channels", key)
            if isinstance(r, dict):
                with self._lock:
                    self._mem[key] = r
            else:
                r = None
        return r

    def status(self, key) -> dict:
        with self._lock:
            if key in self._progress:
                return {"state": "computing", "progress": self._progress[key]}
            err = self._errors.get(key)
        if self._cached(key) is not None:
            return {"state": "ready", "progress": 1.0}
        return {"state": "error", "progress": 0.0, "error": err} if err else {"state": "idle", "progress": 0.0}

    def _run(self, key, path) -> dict:
        def prog(p: float) -> None:
            with self._lock:
                if key in self._progress:
                    self._progress[key] = float(p)
        try:
            if self.heavy is not None:
                with self.heavy:
                    r = self.compute(path, progress=prog)
            else:
                r = self.compute(path, progress=prog)
            self.disk.put("channels", key, r)
            with self._lock:
                self._mem[key] = r
            return r
        except BaseException as exc:
            with self._lock:
                self._errors[key] = str(exc) or type(exc).__name__
            raise
        finally:
            with self._lock:
                self._progress.pop(key, None)

    def get(self, key, path, sync: bool = False) -> dict | None:
        """The result, or None while a background scan runs (started here if needed)."""
        r = self._cached(key)
        if r is not None:
            return r
        with self._lock:
            if key in self._progress:
                return None
            self._errors.pop(key, None)
            self._progress[key] = 0.0
        if sync:
            return self._run(key, path)

        def bg() -> None:
            try:
                self._run(key, path)
            except BaseException:  # noqa: BLE001 - recorded in _errors
                pass
        threading.Thread(target=bg, daemon=True).start()
        return None
