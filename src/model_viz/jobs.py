"""Terrain jobs: single-flight compute with progress, backed by memory and disk caches."""

from __future__ import annotations

import threading

from model_viz.diskcache import DiskCache
from model_viz.readers import tensor_headers
from model_viz.terrain import counted_tensors, model_terrain


def _header_total(path) -> int | None:
    """Counted tensors from the header alone; None when the header cannot be read."""
    try:
        return len(counted_tensors(tensor_headers(path)))
    except (ValueError, OSError):
        return None


class TerrainJobs:
    def __init__(self, disk: DiskCache, mem, heavy: threading.BoundedSemaphore | None = None, compute=None) -> None:
        self.compute = compute or model_terrain
        self.disk = disk
        self.mem = mem  # TerrainCache
        self.heavy = heavy
        self._lock = threading.Lock()
        self._progress: dict = {}
        self._errors: set = set()

    def status(self, key, path) -> dict:
        """{"state","done","total"}; never starts work and never reads weights."""
        t = self.mem.get(key)
        failed = False
        if t is None:
            with self._lock:
                prog = self._progress.get(key)
                if prog is not None:
                    done, total = prog
                    return {"state": "computing", "done": min(done, total), "total": total}
                failed = key in self._errors
            if not failed:
                t = self.disk.get("terrain", key)
                if isinstance(t, dict):
                    self.mem.put(key, t)
                else:
                    t = None
        if t is not None:
            total = _header_total(path) or len(t.get("layers") or [])
            return {"state": "ready", "done": total, "total": total}
        total = _header_total(path)
        if total is None:
            return {"state": "error", "done": 0, "total": 0}
        return {"state": "error" if failed else "missing", "done": 0, "total": total}

    def get(self, key, path) -> dict:
        with self._lock:
            self._errors.discard(key)

        def compute():
            hit = self.disk.get("terrain", key)
            if isinstance(hit, dict):
                return hit
            with self._lock:
                self._progress[key] = [0, _header_total(path) or 0]

            def progress(done: int, total: int) -> None:
                with self._lock:
                    cur = self._progress.get(key)
                    if cur is not None:
                        cur[0] = max(cur[0], done)
                        cur[1] = total
            try:
                if self.heavy is not None:
                    with self.heavy:
                        t = self.compute(path, progress=progress)
                else:
                    t = self.compute(path, progress=progress)
                self.disk.put("terrain", key, t)
                return t
            except BaseException:
                with self._lock:
                    self._errors.add(key)
                raise

        try:
            return self.mem.get_or_compute(key, compute)
        finally:
            with self._lock:
                self._progress.pop(key, None)
