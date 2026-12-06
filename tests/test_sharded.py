import json
import os
import struct
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from model_viz import sharded
from model_viz.readers import read_tensor
from model_viz.server import assign_ids, make_server


def write_st(path, tensors):
    header, blobs, off = {}, [], 0
    for name, arr in tensors:
        raw = np.asarray(arr, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(np.shape(arr)), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def write_index(d, wm, name="m"):
    (d / f"{name}.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))


def make_sharded(d, name="m"):
    write_st(d / "s1.safetensors", [("a", [1.0, 2.0]), ("x", [9.0])])
    write_st(d / "s2.safetensors", [("c", [[1.0, 2.0], [3.0, 4.0]]), ("b", [5.0])])
    write_index(d, {"c": "s2.safetensors", "a": "s1.safetensors", "b": "s2.safetensors"}, name)


class Srv:
    def __init__(self, d):
        self.srv = make_server(d, 0)
        self.t = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.t.start()
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def get(self, path):
        try:
            with urllib.request.urlopen(self.base + path) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def js(self, path):
        s, b = self.get(path)
        return s, json.loads(b)

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.t.join(5)


@pytest.fixture
def mk(tmp_path):
    d = tmp_path / "models"
    d.mkdir()
    servers = []

    def f():
        s = Srv(d)
        servers.append(s)
        return s

    f.dir = d
    yield f
    for s in servers:
        s.close()


def test_listing(mk):
    d = mk.dir
    make_sharded(d)
    write_st(d / "x-00001-of-00002.safetensors", [("q", [1.0])])
    write_st(d / "p.safetensors", [("q", [1.0])])
    _, ents = mk().js("/api/models")
    by = {e["id"]: e for e in ents}
    assert set(by) == {"m", "x-00001-of-00002", "p"}
    assert by["m"] == {"id": "m", "name": "m", "format": "safetensors", "tensor_count": 3, "tensor_error_count": 0}


def test_tensor_order_and_filtering(mk):
    make_sharded(mk.dir)
    s, rows = mk().js("/api/models/m/tensors")
    assert s == 200
    assert [r["name"] for r in rows] == ["a", "c", "b"]  # shard 1, then shard 2 in file order; x excluded


def test_weight_map_tensor_missing_from_shard(mk):
    d = mk.dir
    make_sharded(d)
    write_index(d, {"a": "s1.safetensors", "zz": "s1.safetensors"})
    assert mk().js("/api/models/m/tensors")[0] == 422


def test_shape_render_view(mk):
    make_sharded(mk.dir)
    s = mk()
    st, body = s.js("/api/models/m/shape?tensor=b")
    assert st == 200
    assert s.js("/api/models/m/shape?tensor=nope")[0] == 404
    st, png = s.get("/api/models/m/render.png?tensor=c")
    assert st == 200 and png.startswith(b"\x89PNG")
    st, body = s.js("/api/models/m/render.png")
    assert st == 400
    st, page = s.get("/view")
    assert st == 200 and b"/view/m" in page
    st, page = s.get("/view/m")
    assert st == 200 and b"a" in page


BAD_MAPS = {
    "dotdot": lambda d: {"a": "../o.safetensors"},
    "abs": lambda d: {"a": "/abs/o.safetensors"},
    "backslash": lambda d: {"a": "..\\o.safetensors"},
    "int": lambda d: {"a": 1},
    "null": lambda d: {"a": None},
    "list": lambda d: {"a": ["s1.safetensors"]},
    "empty": lambda d: {},
}


@pytest.mark.parametrize("case", sorted(BAD_MAPS))
def test_bad_weight_map(mk, case):
    d = mk.dir
    write_st(d.parent / "o.safetensors", [("a", [1.0])])
    write_st(d / "s1.safetensors", [("a", [1.0])])
    write_index(d, BAD_MAPS[case](d))
    s = mk()
    assert s.js("/api/models/m/tensors")[0] in (400, 404, 422)
    ents = s.js("/api/models")[1]
    assert "error" in {e["id"]: e for e in ents}["m"]


@pytest.mark.parametrize(
    "text", ["not json", "[1]", "{}", '{"weight_map": []}', '{"weight_map": "x"}', "\xff"]
)
def test_bad_index_documents(mk, text):
    d = mk.dir
    write_st(d / "s1.safetensors", [("a", [1.0])])
    (d / "m.safetensors.index.json").write_text(text, errors="surrogateescape") if text != "\xff" else (
        d / "m.safetensors.index.json"
    ).write_bytes(b"\xff\xfe")
    s = mk()
    assert s.js("/api/models/m/tensors")[0] == 422
    ents = {e["id"]: e for e in s.js("/api/models")[1]}
    assert "error" in ents["m"]
    assert "s1" in ents  # invalid index hides nothing


def test_symlink_shard_outside(mk):
    d = mk.dir
    write_st(d.parent / "o.safetensors", [("a", [1.0])])
    os.symlink(d.parent / "o.safetensors", d / "s1.safetensors")
    write_index(d, {"a": "s1.safetensors"})
    s = mk()
    assert s.js("/api/models/m/tensors")[0] == 422


def test_symlink_index_not_listed(mk):
    d = mk.dir
    make_sharded(d)
    (d / "real.json").write_text((d / "m.safetensors.index.json").read_text())
    (d / "m.safetensors.index.json").unlink()
    os.symlink(d / "real.json", d / "m.safetensors.index.json")
    ents = {e["id"] for e in mk().js("/api/models")[1]}
    assert "m" not in ents
    with pytest.raises(ValueError):
        sharded.read_weight_map(d / "m.safetensors.index.json")


def test_oversized_index(mk, monkeypatch):
    make_sharded(mk.dir)
    monkeypatch.setattr(sharded, "MAX_INDEX_BYTES", 10)
    s = mk()
    assert s.js("/api/models/m/tensors")[0] == 422


def test_shard_bounds(mk):
    d = mk.dir
    make_sharded(d)
    (d / "s2.safetensors").write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
    s = mk()
    assert s.js("/api/models/m/tensors")[0] == 422
    assert "error" in {e["id"]: e for e in s.js("/api/models")[1]}["m"]


def test_cache_invalidation(mk, monkeypatch):
    from model_viz import server

    calls = []
    orig = server.read_safetensors
    monkeypatch.setattr(server, "read_safetensors", lambda p: (calls.append(1), orig(p))[1])
    d = mk.dir
    make_sharded(d)
    s = mk()
    s.get("/api/models/m/tensors")
    s.get("/api/models/m/tensors")
    assert len(calls) == 1
    st = (d / "s2.safetensors").stat()
    os.utime(d / "s2.safetensors", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    s.get("/api/models/m/tensors")
    assert len(calls) == 2
    idx = d / "m.safetensors.index.json"
    st = idx.stat()
    os.utime(idx, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    s.get("/api/models/m/tensors")
    assert len(calls) == 3


@pytest.mark.parametrize("other", ["m.safetensors", "m.gguf"])
def test_id_collisions(tmp_path, other):
    make_sharded(tmp_path)
    (tmp_path / other).write_bytes(b"")
    ids = assign_ids(tmp_path)
    assert set(ids) == {"m.safetensors.index.json", other}


def test_read_tensor_correct_shard(tmp_path):
    make_sharded(tmp_path)
    idx = tmp_path / "m.safetensors.index.json"
    shape, vals = read_tensor(idx, "b")
    assert shape == (1,) and float(np.asarray(vals)[0]) == 5.0
    assert read_tensor(idx, "x") is None


def test_missing_shard_hides_survivor(mk):
    d = mk.dir
    write_st(d / "a.safetensors", [("q", [1.0])])
    write_index(d, {"q": "a.safetensors", "r": "b.safetensors"})
    _, ents = mk().js("/api/models")
    assert [e["id"] for e in ents] == ["m"]
    assert "error" not in ents[0] and ents[0]["tensor_count"] == 2


def test_mixed_index_hides_valid_shard(mk):
    d = mk.dir
    write_st(d / "a.safetensors", [("q", [1.0])])
    write_index(d, {"q": "a.safetensors", "r": "../evil.safetensors"})
    _, ents = mk().js("/api/models")
    assert [e["id"] for e in ents] == ["m"]
    assert "error" in ents[0]


def test_subdir_name_not_hidden(mk):
    d = mk.dir
    write_st(d / "s1.safetensors", [("q", [1.0])])
    write_index(d, {"q": "sub/s1.safetensors"})
    _, ents = mk().js("/api/models")
    assert {e["id"] for e in ents} == {"m", "s1"}


def test_render_missing_shard_422(mk):
    d = mk.dir
    write_st(d / "s1.safetensors", [("a", [1.0])])
    write_index(d, {"a": "s1.safetensors", "b": "gone.safetensors"})
    s = mk()
    ids = [e["id"] for e in s.js("/api/models")[1]]
    assert "m" in ids
    assert s.js("/api/models/m/render.png?tensor=b")[0] == 422


@pytest.mark.parametrize("v,ok", [
    ("a.safetensors", True), ("sub/a.safetensors", True), ("a/b/c.safetensors", True),
    ("/abs/a.safetensors", False), ("../a.safetensors", False), ("sub/../a.safetensors", False),
    ("./a.safetensors", False), ("sub//a.safetensors", False), ("sub\\a.safetensors", False),
    ("a\0.safetensors", False), ("C:/a.safetensors", False), ("C:a.safetensors", False),
    ("sub/", False), ("a.bin", False), (3, False),
])
def test_valid_shard_path(v, ok):
    assert sharded._valid_shard_path(v) is ok


def test_subdir_shard_works(mk):
    d = mk.dir
    (d / "sub").mkdir()
    write_st(d / "sub" / "x.safetensors", [("q", [1.0, 2.0])])
    write_index(d, {"q": "sub/x.safetensors"})
    idx = d / "m.safetensors.index.json"
    assert sharded.read_weight_map(idx) == {"q": "sub/x.safetensors"}
    assert sharded.shard_plan(idx) == [(d / "sub" / "x.safetensors", frozenset({"q"}))]
    assert read_tensor(idx, "q")[0] == (2,)
    assert len(sharded.path_signature(idx)) == 2
    s = mk()
    _, ents = s.js("/api/models")
    assert [e["id"] for e in ents] == ["m"] and ents[0]["tensor_count"] == 1
    st, rows = s.js("/api/models/m/tensors")
    assert st == 200 and rows[0]["name"] == "q" and "error" not in rows[0]


def _rejected(mk, setup):
    d = mk.dir
    setup(d)
    _, ents = mk().js("/api/models")
    m = [e for e in ents if e["id"] == "m"][0]
    assert "error" in m
    assert mk().js("/api/models/m/tensors")[0] == 422


def test_symlinked_subdir_inside(mk):
    def setup(d):
        (d / "real").mkdir()
        write_st(d / "real" / "x.safetensors", [("q", [1.0])])
        os.symlink(d / "real", d / "sub")
        write_index(d, {"q": "sub/x.safetensors"})
    _rejected(mk, setup)


def test_symlinked_subdir_outside(mk, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    write_st(out / "x.safetensors", [("q", [1.0])])

    def setup(d):
        os.symlink(out, d / "sub")
        write_index(d, {"q": "sub/x.safetensors"})
    _rejected(mk, setup)


def test_symlinked_shard_in_subdir_outside(mk, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    write_st(out / "x.safetensors", [("q", [1.0])])

    def setup(d):
        (d / "sub").mkdir()
        os.symlink(out / "x.safetensors", d / "sub" / "x.safetensors")
        write_index(d, {"q": "sub/x.safetensors"})
    _rejected(mk, setup)


def test_symlink_to_prefix_sibling(mk):
    def setup(d):
        sib = Path(str(d) + "2")
        sib.mkdir()
        write_st(sib / "x.safetensors", [("q", [1.0])])
        os.symlink(sib, d / "sub")
        write_index(d, {"q": "sub/x.safetensors"})
    _rejected(mk, setup)


@pytest.mark.parametrize("bad", ["../evil.safetensors", "/etc/x.safetensors", "sub/../x.safetensors", "s\\x.safetensors"])
def test_hostile_value_alongside_valid(mk, bad):
    d = mk.dir
    write_st(d / "a.safetensors", [("q", [1.0])])
    write_st(d / "o.safetensors", [("z", [1.0])])
    write_index(d, {"q": "a.safetensors", "r": bad})
    write_st(d / "other.safetensors", [("w", [1.0])])
    _, ents = mk().js("/api/models")
    by = {e["id"]: e for e in ents}
    assert "error" in by["m"] and "other" in by and "error" not in by["other"] and "a" not in by


def test_missing_shard_rows(mk):
    d = mk.dir
    (d / "sub").mkdir()
    write_st(d / "a.safetensors", [("q", [1.0, 2.0])])
    write_index(d, {"q": "a.safetensors", "r": "sub/gone.safetensors", "t": "gone2.safetensors"})
    idx = d / "m.safetensors.index.json"
    assert len(sharded.read_weight_map(idx)) == 3
    assert [p.name for p, _ in sharded.shard_plan(idx)] == ["a.safetensors"]
    assert [r for r, _ in sharded.missing_plan(idx)] == ["gone2.safetensors", "sub/gone.safetensors"]
    s = mk()
    _, ents = s.js("/api/models")
    assert [e["id"] for e in ents] == ["m"] and ents[0]["tensor_count"] == 3
    st, rows = s.js("/api/models/m/tensors")
    by = {r["name"]: r for r in rows}
    assert st == 200 and "error" not in by["q"]
    assert "missing" in by["r"]["error"] and "sub/gone.safetensors" in by["r"]["error"]
    assert "missing" in by["t"]["error"]
    assert s.js("/api/models/m/render.png?tensor=r")[0] == 422


def test_listing_hides_named_shards_and_skips_subdirs(mk):
    d = mk.dir
    (d / "sub").mkdir()
    write_st(d / "sub" / "deep.safetensors", [("q", [1.0])])
    write_st(d / "a.safetensors", [("w", [1.0])])
    write_index(d, {"q": "sub/deep.safetensors", "w": "a.safetensors", "e": "b.safetensors"})
    assert sharded.referenced_names(d / "m.safetensors.index.json") == {"a.safetensors", "b.safetensors"}
    _, ents = mk().js("/api/models")
    assert [e["id"] for e in ents] == ["m"]


def test_signature_tracks_missing_shard(mk):
    d = mk.dir
    write_st(d / "a.safetensors", [("q", [1.0])])
    write_index(d, {"q": "a.safetensors", "r": "sub/b.safetensors"})
    idx = d / "m.safetensors.index.json"
    before = sharded.path_signature(idx)
    (d / "sub").mkdir()
    write_st(d / "sub" / "b.safetensors", [("r", [1.0])])
    assert sharded.path_signature(idx) != before
