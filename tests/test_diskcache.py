import json
import os

import numpy as np

from model_viz.diskcache import DiskCache, default_cache_dir
from model_viz.sharded import path_signature
from tests.test_fingerprint import write_st


def _key(p):
    return (str(p.resolve()), path_signature(p))


def test_round_trip_and_restart(tmp_path):
    f = tmp_path / "m.safetensors"
    write_st(f, [("w", np.ones((2, 2)))])
    c = DiskCache(tmp_path / "c")
    c.put("terrain", _key(f), {"a": [1, 2.5, float("nan")]})
    assert c.get("terrain", _key(f)) == {"a": [1, 2.5, None]}
    assert DiskCache(tmp_path / "c").get("terrain", _key(f)) == {"a": [1, 2.5, None]}
    assert c.get("stats", _key(f)) is None
    for p in (tmp_path / "c").rglob("*.json"):
        json.loads(p.read_text())  # plain JSON


def test_damaged_entries_are_misses(tmp_path):
    f = tmp_path / "m.safetensors"
    write_st(f, [("w", np.ones((2, 2)))])
    c = DiskCache(tmp_path / "c")
    k = _key(f)
    c.put("stats", k, [1])
    (entry,) = list((tmp_path / "c").rglob("*.json"))
    good = entry.read_bytes()
    for bad in (good[: len(good) // 2], b"garbage", b"[1, 2]", b'{"version": 99, "key": [], "payload": 1}',
                good.replace(b'"version": 1', b'"version": 7'), b""):
        entry.write_bytes(bad)
        assert c.get("stats", k) is None
    c.put("stats", k, [2])  # recomputed value overwrites the damaged entry
    assert c.get("stats", k) == [2]


def test_key_changes_with_file(tmp_path):
    f = tmp_path / "m.safetensors"
    write_st(f, [("w", np.ones((2, 2)))])
    c = DiskCache(tmp_path / "c")
    c.put("stats", _key(f), [1])
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert c.get("stats", _key(f)) is None
    c.put("stats", _key(f), [2])
    write_st(f, [("w", np.ones((3, 3)))])
    assert c.get("stats", _key(f)) is None


def test_unwritable_and_disabled(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    c = DiskCache(blocker / "sub")
    c.put("stats", ("a", 1), [1])  # does not raise
    assert c.get("stats", ("a", 1)) is None
    n = DiskCache(None)
    n.put("stats", ("a", 1), [1])
    assert n.get("stats", ("a", 1)) is None


def test_default_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_VIZ_CACHE", str(tmp_path))
    assert default_cache_dir() == tmp_path
    monkeypatch.delenv("MODEL_VIZ_CACHE")
    assert default_cache_dir().parts[-2:] == (".cache", "model-viz")
