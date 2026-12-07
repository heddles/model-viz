"""On-disk JSON cache for terrain, statistics and fingerprints.

Key = resolved path + file signature + payload version. Entries are plain JSON (no
pickle); a damaged or mismatched entry reads as a miss so the caller recomputes it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from pathlib import Path

from model_viz.fingerprint import FINGERPRINT_VERSION
from model_viz.terrain import TERRAIN_VERSION
from model_viz.channels import CHANNELS_VERSION

PAYLOAD_VERSIONS = {"terrain": TERRAIN_VERSION, "terrain_cells": TERRAIN_VERSION, "stats": 1, "channels": CHANNELS_VERSION, "inspect": 2, "insights": 1, "fingerprint": FINGERPRINT_VERSION}


def default_cache_dir() -> Path:
    env = os.environ.get("MODEL_VIZ_CACHE")
    return Path(env) if env else Path.home() / ".cache" / "model-viz"


def finite(obj):
    """Replace non-finite floats with None so the output is strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    return obj


class DiskCache:
    def __init__(self, root: Path | None) -> None:
        self.root = None if root is None else Path(root)

    @staticmethod
    def _key(kind: str, key: tuple) -> list:
        return json.loads(json.dumps([list(key), PAYLOAD_VERSIONS[kind]]))

    def _file(self, kind: str, k: list) -> Path:
        digest = hashlib.sha256(json.dumps(k).encode()).hexdigest()
        return self.root / kind / f"{digest}.json"  # type: ignore[operator]

    def get(self, kind: str, key: tuple):
        """The cached payload, or None on a miss or any damage."""
        if self.root is None:
            return None
        try:
            k = self._key(kind, key)
            with self._file(kind, k).open("rb") as f:
                entry = json.loads(f.read())
            if not isinstance(entry, dict) or entry.get("version") != PAYLOAD_VERSIONS[kind] or entry.get("key") != k:
                return None
            return entry.get("payload")
        except (OSError, ValueError, TypeError, RecursionError, MemoryError):
            return None

    def put(self, kind: str, key: tuple, payload: object) -> None:
        """Store payload atomically; never raises."""
        if self.root is None:
            return
        tmp = None
        try:
            k = self._key(kind, key)
            dest = self._file(kind, k)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}")
            data = json.dumps({"version": PAYLOAD_VERSIONS[kind], "key": k, "payload": finite(payload)},
                              allow_nan=False).encode()
            tmp.write_bytes(data)
            os.replace(tmp, dest)
        except (OSError, ValueError, TypeError):
            if tmp is not None:
                try:
                    tmp.unlink()
                except OSError:
                    pass
