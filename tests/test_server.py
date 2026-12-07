import time
import http.client
import json
import math
import struct
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from model_viz.server import make_server


def write_st(path, tensors):
    header, blobs, off = {}, [], 0
    for name, arr in tensors:
        raw = np.asarray(arr, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(np.shape(arr)), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


A = [1.0, 2.0, 0.0, 5.0]
B = [[0.5, -0.5, 0.0], [3.0, 3.0, 1.0]]


@pytest.fixture
def base(tmp_path):
    d = tmp_path / "models"
    d.mkdir()
    write_st(d / "good.safetensors", [("b", B), ("a", A)])
    (d / "bad.safetensors").write_bytes(struct.pack("<Q", 1 << 60) + b"{}")
    (d / "g1.gguf").write_bytes(b"GGUF")
    (d / "empty.safetensors").write_bytes(b"")
    (d / "trunc.safetensors").write_bytes(struct.pack("<Q", 100) + b"{}")
    huge = json.dumps({"t": {"dtype": "F32", "shape": [1 << 62, 1 << 62], "data_offsets": [0, 4]}}).encode()
    (d / "huge.safetensors").write_bytes(struct.pack("<Q", len(huge)) + huge + b"\0" * 4)
    nest = b"[" * 100000
    (d / "nested.safetensors").write_bytes(struct.pack("<Q", len(nest)) + nest)
    (d / "benchmarks.json").write_text("{}")
    (tmp_path / "x.safetensors").write_bytes(b"secret")
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()
    t.join(5)


def req(url, method="GET"):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method=method)) as r:
            return r.status, json.loads(r.read()), r.headers
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), e.headers


def test_list(base):
    t0 = time.monotonic()
    st, body, _ = req(base + "/api/models")
    assert time.monotonic() - t0 < 2
    assert st == 200
    by = {m["id"]: m for m in body}
    assert set(by) == {"good", "bad", "g1", "empty", "trunc", "huge", "nested"}
    for k in ("empty", "trunc", "huge", "nested"):
        assert isinstance(by[k]["error"], str)
    assert req(base + "/api/models/good/tensors")[0] == 200
    assert "error" in by["g1"] and by["g1"]["format"] == "gguf"
    assert by["good"] == {"id": "good", "name": "good", "format": "safetensors", "tensor_count": 2, "tensor_error_count": 0}
    assert "error" in by["bad"]


def test_tensors(base):
    st, rows, _ = req(base + "/api/models/good/tensors")
    assert st == 200
    assert [r["name"] for r in rows] == ["b", "a"]
    for r, vals in zip(rows, [np.ravel(B), np.array(A)]):
        assert r["dtype"] == "F32"
        assert math.isclose(r["mean"], vals.mean())
        assert math.isclose(r["std"], vals.std())
        assert math.isclose(r["l2_norm"], math.sqrt((vals**2).sum()))
        assert math.isclose(r["zero_fraction"], (vals == 0).mean())
    assert rows[0]["shape"] == [2, 3]


def test_errors_and_recovery(base):
    st, body, _ = req(base + "/api/models/nope/tensors")
    assert st == 404 and "error" in body
    st, body, _ = req(base + "/api/models/bad/tensors")
    assert st in (400, 422) and "error" in body
    assert req(base + "/api/models/good/tensors")[0] == 200


@pytest.mark.parametrize("mid", ["..%2fx", "../x", "%2e%2e%2fx", "a%5cb", "..", "good%2f..%2fgood", "x"])
def test_bad_ids(base, mid):
    st, body, _ = req(base + f"/api/models/{mid}/tensors")
    assert 400 <= st < 500 and "error" in body


def test_sculpture_removed(base):
    assert req(base + "/api/models/good/sculpture")[0] == 404


def test_paths_methods(base):
    assert req(base + "/nothing")[0] == 404
    assert req(base + "/api/models?x=1")[0] == 200
    st, _, h = req(base + "/api/models", "POST")
    assert st == 405 and "GET" in h["Allow"]
    assert req(base + "/api/models/good/tensors", "DELETE")[0] == 405


def test_non_finite_is_strict_json(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    write_st(d / "nan.safetensors", [("t", [float("nan"), float("inf")])])
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/api/models/nan/tensors"
        with urllib.request.urlopen(url) as r:
            raw = r.read().decode()
        assert "NaN" not in raw and "Infinity" not in raw
        row = json.loads(raw, parse_constant=lambda c: pytest.fail(c))[0]
        assert row["mean"] is None and row["std"] is None and row["l2_norm"] is None
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def write_gguf(path, tensors=((("blk.0.weight"), [4, 3], 0),), arrays=None, kvs=b"", kv_count=0):
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), kv_count) + kvs
    off, blob = 0, b""
    for name, dims, dt in tensors:
        n = int(np.prod(dims))
        if arrays and name in arrays:
            data = arrays[name].astype("<f4").tobytes()
        else:
            data = np.arange(n, dtype="<f4").tobytes()
        out += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", len(dims))
        out += b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", dt, off)
        blob += data + b"\0" * (-len(data) % 32)
        off = len(blob)
    out += b"\0" * (-len(out) % 32) + blob
    path.write_bytes(out)


def raw(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def test_gguf_end_to_end(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    rng = np.random.default_rng(0)
    w = rng.normal(size=12).astype("<f4")
    v = rng.normal(2, 3, size=10).astype("<f4")
    kv = struct.pack("<Q", 12) + b"general.name" + struct.pack("<I", 8) + struct.pack("<Q", 4) + b"toy!"
    write_gguf(d / "toy.gguf", [("blk.0.weight", [4, 3], 0), ("blk.0.bias", [10], 0)],
               arrays={"blk.0.weight": w, "blk.0.bias": v}, kvs=kv, kv_count=1)
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    b = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, body, _ = req(b + "/api/models")
        item = [m for m in body if m["id"] == "toy"][0]
        assert st == 200 and item["format"] == "gguf" and "error" not in item
        assert item["tensor_count"] == 2
        st, rows, _ = req(b + "/api/models/toy/tensors")
        assert st == 200 and len(rows) == 2
        for row, (name, shape, arr) in zip(rows, [("blk.0.weight", [3, 4], w), ("blk.0.bias", [10], v)]):
            a = arr.astype(np.float64)
            assert row["name"] == name and row["shape"] == shape and row["dtype"] == "F32"
            assert row["mean"] == pytest.approx(a.mean(), rel=1e-9)
            assert row["std"] == pytest.approx(a.std(), rel=1e-9)
        st, sh, _ = req(b + "/api/models/toy/shape")
        assert st == 200
        pts = {x["name"]: x["points"] for x in sh["tensors"]}
        assert set(pts) == {"blk.0.weight", "blk.0.bias"}
        for p in pts.values():
            assert p and all(len(q) == 3 for q in p)
        for name in pts:
            st, data, h = raw(b + "/api/models/toy/render.png?tensor=" + name)
            assert st == 200 and h.get_content_type() == "image/png"
            assert data.startswith(b"\x89PNG\r\n\x1a\n")
        st, body, _ = req(b + "/api/models/toy/render.png?tensor=nope")
        assert 400 <= st < 500 and "error" in body
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def test_gguf_listing_and_tensors(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    write_gguf(d / "g1.gguf")
    full = (d / "g1.gguf").read_bytes()
    (d / "trunc.gguf").write_bytes(full[:-40])
    write_st(d / "g1.safetensors", [("s", A)])
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    b = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        _, body, _ = req(b + "/api/models")
        by = [(m["id"], m["format"]) for m in body]
        assert ("g1.gguf", "gguf") in by and ("g1.safetensors", "safetensors") in by
        assert any(m["id"] == "trunc" and "error" in m for m in body)
        st, _, _ = req(b + "/api/models/trunc/tensors")
        assert st == 422
        st, rows, _ = req(b + "/api/models/g1.safetensors/tensors")
        assert st == 200 and rows[0]["name"] == "s"
        assert req(b + "/api/models/g1/tensors")[0] == 404
        (d / "g1.safetensors").unlink()
        st, rows, _ = req(b + "/api/models/g1/tensors")
        assert st == 200 and rows[0]["shape"] == [3, 4]
        assert req(b + "/api/models")[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


# ---- stats cache ----
import os
from model_viz import server as srvmod
from model_viz.server import StatsCache


@pytest.fixture
def cached(tmp_path, monkeypatch):
    d = tmp_path / "m"
    d.mkdir()
    calls = []
    real = srvmod.read_safetensors

    def counting(p):
        calls.append(p)
        return real(p)

    monkeypatch.setattr(srvmod, "read_safetensors", counting)
    srv = make_server(d, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield d, f"http://127.0.0.1:{srv.server_address[1]}", calls
    srv.shutdown()
    srv.server_close()


def body(url):
    with urllib.request.urlopen(url) as r:
        return r.read()


def status(url):
    try:
        return urllib.request.urlopen(url).status
    except urllib.error.HTTPError as e:
        return e.code


def test_tensors_cached_once(cached):
    d, url, calls = cached
    write_st(d / "m.safetensors", [("b", B), ("a", A)])
    b1 = body(url + "/api/models/m/tensors")
    b2 = body(url + "/api/models/m/tensors")
    assert b1 == b2 and len(calls) == 1


def test_rewrite_invalidates(cached):
    d, url, calls = cached
    p = d / "m.safetensors"
    write_st(p, [("a", A)])
    b1 = body(url + "/api/models/m/tensors")
    write_st(p, [("a", A + [9.0])])
    b2 = body(url + "/api/models/m/tensors")
    assert b1 != b2 and len(calls) == 2


def test_same_size_new_mtime(cached):
    d, url, calls = cached
    p = d / "m.safetensors"
    write_st(p, [("a", A)])
    stt = p.stat()
    b1 = body(url + "/api/models/m/tensors")
    write_st(p, [("a", [4.0, 3.0, 2.0, 1.0])])
    assert p.stat().st_size == stt.st_size
    os.utime(p, ns=(stt.st_atime_ns, stt.st_mtime_ns + 1_000_000_000))
    b2 = body(url + "/api/models/m/tensors")
    assert b1 != b2 and len(calls) == 2


def test_errors_not_cached(cached):
    d, url, calls = cached
    p = d / "m.safetensors"
    p.write_bytes(struct.pack("<Q", 1 << 60) + b"{}")
    assert status(url + "/api/models/m/tensors") == 422
    assert status(url + "/api/models/m/tensors") == 422
    assert len(calls) == 2
    stt = p.stat()
    write_st(p, [("a", A)])
    os.utime(p, ns=(stt.st_atime_ns, stt.st_mtime_ns + 1_000_000_000))
    assert status(url + "/api/models/m/tensors") == 200
    assert status(url + "/api/models/nope/tensors") == 404
    assert len(calls) == 3


def test_mid_read_modification_not_stored(cached, monkeypatch):
    d, url, calls = cached
    p = d / "m.safetensors"
    write_st(p, [("a", A)])
    real = srvmod.read_safetensors.__wrapped__ if hasattr(srvmod.read_safetensors, "__wrapped__") else None
    inner = srvmod.read_safetensors

    def racing(path):
        rows = list(inner(path))
        write_st(path, [("a", A + [7.0])])
        return rows

    monkeypatch.setattr(srvmod, "read_safetensors", racing)
    body(url + "/api/models/m/tensors")
    monkeypatch.setattr(srvmod, "read_safetensors", inner)
    n = len(calls)
    b = json.loads(body(url + "/api/models/m/tensors"))
    assert len(calls) == n + 1
    assert b[0]["shape"] == [5]


def test_cache_lru_and_stale():
    c = StatsCache(2)
    c.put(("a", 1, 1), [1])
    c.put(("b", 1, 1), [2])
    assert c.get(("a", 1, 1)) == [1]
    c.put(("c", 1, 1), [3])
    assert c.get(("b", 1, 1)) is None and len(c) == 2
    c.put(("a", 2, 1), [4])
    assert c.get(("a", 1, 1)) is None and c.get(("a", 2, 1)) == [4]


def test_cache_threads(cached):
    c = StatsCache(4)
    errs = []

    def work(i):
        try:
            for j in range(200):
                k = (str(j % 20), 1, 1)
                c.put(k, [i])
                c.get(k)
                assert len(c) <= 4
        except Exception as e:  # pragma: no cover
            errs.append(e)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs
    d, url, calls = cached
    write_st(d / "m.safetensors", [("a", A)])
    out = []
    ts = [threading.Thread(target=lambda: out.append(body(url + "/api/models/m/tensors"))) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(set(out)) == 1 and len(out) == 8


def _serve(d):
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, t, f"http://127.0.0.1:{srv.server_address[1]}"


def test_all_non_finite_and_shape_render(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    write_st(d / "nan.safetensors", [("t", [float("nan"), float("inf")]), ("u", [1.0, float("nan"), 3.0])])
    srv, t, base = _serve(d)
    try:
        with urllib.request.urlopen(base + "/api/models/nan/tensors") as r:
            assert r.status == 200
            rows = {x["name"]: x for x in json.loads(r.read())}
        assert rows["t"]["mean"] is None and rows["t"]["std"] is None and rows["t"]["l2_norm"] is None
        assert rows["t"]["nonfinite_count"] == 2
        assert rows["u"]["mean"] == 2.0 and rows["u"]["nonfinite_count"] == 1
        with urllib.request.urlopen(base + "/api/models/nan/shape") as r:
            raw = r.read().decode()
        assert "NaN" not in raw and "Infinity" not in raw
        shape = json.loads(raw)
        assert "t" in raw and "u" in raw and shape
        with urllib.request.urlopen(base + "/api/models/nan/render.png?tensor=t") as r:
            assert r.read(8) == b"\x89PNG\r\n\x1a\n"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def _shape_checks(b, mid, names):
    st, full, _ = req(b + f"/api/models/{mid}/shape")
    assert st == 200 and [t["name"] for t in full["tensors"]] == names
    assert len(names) >= 2
    for t in full["tensors"]:
        st, one, _ = req(b + f"/api/models/{mid}/shape?tensor=" + t["name"])
        assert st == 200 and one == {"tensors": [t]}
    st, body, h = req(b + f"/api/models/{mid}/shape?tensor=nope")
    assert st == 404 and "error" in body and h.get_content_type() == "application/json"
    st, empty, _ = req(b + f"/api/models/{mid}/shape?tensor=")
    assert st == 400 and "tensor" in empty["error"]
    return full


def test_shape_tensor_filter_safetensors(base, tmp_path):
    from model_viz.shape import model_shape
    full = _shape_checks(base, "good", ["b", "a"])
    assert full == json.loads(json.dumps(model_shape(tmp_path / "models" / "good.safetensors")))
    st, body, _ = req(base + "/api/models/nope/shape?tensor=a")
    assert st == 404 and body["error"] == "unknown model"
    st, body, _ = req(base + "/api/models/trunc/shape?tensor=a")
    assert st == 422 and "error" in body


def test_shape_multiple_tensors(base):
    u = base + "/api/models/good/shape"
    _, full, _ = req(u)
    by = {t["name"]: t for t in full["tensors"]}
    st, body, _ = req(u + "?tensor=a&tensor=b")
    assert st == 200 and body == {"tensors": [by["a"], by["b"]]}
    st, body, _ = req(u + "?tensor=b&tensor=a")
    assert st == 200 and body == {"tensors": [by["b"], by["a"]]}
    st, body, _ = req(u + "?tensor=a&tensor=a")
    assert st == 200 and body == {"tensors": [by["a"]]}
    st, body, _ = req(u + "?tensor=&tensor=a")
    assert st == 200 and body == {"tensors": [by["a"]]}
    for q in ("?tensor=a&tensor=x", "?tensor=x&tensor=a"):
        st, body, _ = req(u + q)
        assert st == 404 and body == {"error": "unknown tensor"}
    st, body, _ = req(base + "/api/models/trunc/shape?tensor=a&tensor=b")
    assert st == 422 and "error" in body


def test_shape_tensor_filter_gguf(tmp_path):
    from model_viz.shape import model_shape
    d = tmp_path / "m"
    d.mkdir()
    write_gguf(d / "toy.gguf", [("w", [4, 3], 0), ("v", [10], 0)])
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        full = _shape_checks(f"http://127.0.0.1:{srv.server_address[1]}", "toy", ["w", "v"])
        assert full == json.loads(json.dumps(model_shape(d / "toy.gguf")))
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def noredirect(base, path, method="GET"):
    c = http.client.HTTPConnection(base.removeprefix("http://"), timeout=5)
    try:
        c.request(method, path)
        r = c.getresponse()
        return r.status, r.getheader("Location"), r.getheader("Content-Type"), r.read()
    finally:
        c.close()


def test_root_redirects_to_view(base):
    st, loc, _, body = noredirect(base, "/")
    assert (st, loc, body) == (302, "/view", b"")
    assert noredirect(base, "/", "POST")[0] == 405


def test_view_unchanged_and_other_paths_404(base):
    st, loc, ctype, body = noredirect(base, "/view")
    assert st == 200 and loc is None and ctype == "text/html; charset=utf-8" and body
    for p in ("/viewer", "/index.html"):
        st, _, _, body = noredirect(base, p)
        assert st == 404 and json.loads(body) == {"error": "not found"}


# ---- disambiguated ids ----
from model_viz.server import assign_ids


def _serve(d):
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, t, f"http://127.0.0.1:{srv.server_address[1]}"


def test_same_stem_pair_ids(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    write_gguf(d / "pair.gguf")
    write_st(d / "pair.safetensors", [("only_st", A), ("other", B)])
    write_st(d / "solo.safetensors", [("z", A)])
    srv, t, b = _serve(d)
    try:
        _, body, _ = req(b + "/api/models")
        ids = [m["id"] for m in body]
        assert sorted(ids) == ["pair.gguf", "pair.safetensors", "solo"]
        st, rows, _ = req(b + "/api/models/pair.safetensors/tensors")
        assert st == 200 and sorted(r["name"] for r in rows) == ["only_st", "other"]
        st, rows, _ = req(b + "/api/models/pair.gguf/tensors")
        assert st == 200 and rows and rows[0]["shape"] == [3, 4]
        assert req(b + "/api/models/pair.safetensors/shape?tensor=only_st")[0] == 200
        assert req(b + "/api/models/pair.gguf/shape?tensor=only_st")[0] == 404
        st, data, h = raw(b + "/api/models/pair.safetensors/render.png?tensor=only_st")
        assert st == 200 and data.startswith(b"\x89PNG")
        assert req(b + "/api/models/pair.gguf/render.png?tensor=only_st")[0] == 404
        for ep in ("tensors", "shape", "render.png?tensor=only_st"):
            st, body, _ = req(b + f"/api/models/pair/{ep}")
            assert st == 404
            assert body == {"error": "unknown model; did you mean: pair.gguf, pair.safetensors"}
            st, body, _ = req(b + f"/api/models/nope/{ep}")
            assert st == 404 and body == {"error": "unknown model"}
            st, body, _ = req(b + f"/api/models/solo.x/{ep}")
            assert st == 404 and body == {"error": "unknown model"}
        assert req(b + "/api/models/solo/tensors")[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def test_ids_stable_and_collision(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    for n in ("a.gguf.safetensors", "a.safetensors"):
        write_st(d / n, [(n, A)])
    write_gguf(d / "a.gguf")
    ids = assign_ids(d)
    assert sorted(ids) == ["a.gguf", "a.gguf.safetensors", "a.safetensors"]
    assert all(k == v.name for k, v in ids.items())
    assert list(assign_ids(d)) == list(ids)
    srv, t, b = _serve(d)
    try:
        first = req(b + "/api/models")[1]
        assert req(b + "/api/models")[1] == first
        st, rows, _ = req(b + "/api/models/a.gguf.safetensors/tensors")
        assert st == 200 and rows[0]["name"] == "a.gguf.safetensors"
        assert req(b + "/api/models/a/tensors")[0] == 404
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)
    srv2 = make_server(d, 0)
    srv2.server_close()
    assert list(assign_ids(srv2.models_dir)) == list(ids)


def _http(base, method, path):
    c = http.client.HTTPConnection(base.split("//")[1])
    c.request(method, path)
    r = c.getresponse()
    out = (r.status, {k.lower(): v for k, v in r.getheaders()}, r.read())
    c.close()
    return out


def test_head_view(base):
    st, h, b = _http(base, "HEAD", "/view")
    assert st == 200 and h["content-type"] == "text/html; charset=utf-8" and b == b""


@pytest.mark.parametrize("p", ["/view", "/api/models", "/api/models/good/tensors", "/api/models/good/shape"])
def test_head_matches_get(base, p):
    gs, gh, gb = _http(base, "GET", p)
    hs, hh, hb = _http(base, "HEAD", p)
    assert gs == hs == 200 and hb == b"" and gb
    assert hh["content-type"] == gh["content-type"]
    assert hh["content-length"] == gh["content-length"] == str(len(gb))


def test_head_unknown_model(base):
    st, _, b = _http(base, "HEAD", "/api/models/nope/tensors")
    assert st == 404 and b == b""


def test_view_unknown_html_404(base):
    for m in ("GET", "HEAD"):
        st, h, b = _http(base, m, "/view/x")
        assert st == 404 and h["content-type"].startswith("text/html")
        assert (b == b"") == (m == "HEAD")
    st, h, b = _http(base, "GET", "/view/%3Cscript%3E")
    assert st == 404 and b"<script>" not in b and b"&lt;script&gt;" in b


def test_unchanged_post_view_and_json_404(base):
    st, h, _ = _http(base, "POST", "/view")
    assert st == 405 and "allow" in h
    st, h, _ = _http(base, "GET", "/nothing")
    assert st == 404 and h["content-type"] == "application/json"


# ---- render.png cache ----
from model_viz.server import RenderCache


@pytest.fixture
def rcache(tmp_path, monkeypatch):
    d = tmp_path / "r"
    d.mkdir()
    calls = []
    real = srvmod.render_png

    def counting(pts, *a, **k):
        calls.append(1)
        return real(pts, *a, **k)

    monkeypatch.setattr(srvmod, "render_png", counting)
    srv = make_server(d, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield d, f"http://127.0.0.1:{srv.server_address[1]}", calls, srv
    srv.shutdown()
    srv.server_close()


W = [[1.0, 2.0, 0.0], [5.0, -1.0, 3.0]]


def _wh(b):
    import struct

    return struct.unpack(">II", b[16:24])


def test_render_dims_honoured(rcache):
    d, url, calls, _ = rcache
    write_st(d / "m.safetensors", [("w", W)])
    u = url + "/api/models/m/render.png?tensor=w"
    assert _wh(body(u + "&width=40&height=70")) == (40, 70)
    assert _wh(body(u + "&width=4096&height=1")) == (4096, 1)
    assert _wh(body(u + "&width=50")) == (50, 256)
    assert _wh(body(u + "&height=50")) == (256, 50)
    assert body(u) == body(u + "&width=256&height=256")


def test_render_sizes_coexist_and_invalidate(rcache):
    d, url, calls, _ = rcache
    p = d / "m.safetensors"
    write_st(p, [("w", W)])
    a, b = url + "/api/models/m/render.png?tensor=w&width=30&height=40", url + "/api/models/m/render.png?tensor=w&width=60"
    for _ in range(2):
        assert _wh(body(a)) == (30, 40) and _wh(body(b)) == (60, 256)
    assert len(calls) == 2
    write_st(p, [("w", W), ("x", W)])
    assert _wh(body(a)) == (30, 40)
    assert len(calls) == 3


def test_render_cached_once(rcache):
    d, url, calls, _ = rcache
    write_st(d / "m.safetensors", [("w", W)])
    u = url + "/api/models/m/render.png?tensor=w"
    assert body(u) == body(u) and len(calls) == 1


def test_render_size_change_invalidates(rcache):
    d, url, calls, _ = rcache
    write_st(d / "m.safetensors", [("w", W)])
    u = url + "/api/models/m/render.png?tensor=w"
    body(u)
    write_st(d / "m.safetensors", [("w", W), ("z", [1.0])])
    body(u)
    assert len(calls) == 2


def test_render_mtime_change_invalidates(rcache):
    d, url, calls, _ = rcache
    f = d / "m.safetensors"
    write_st(f, [("w", W)])
    u = url + "/api/models/m/render.png?tensor=w"
    body(u)
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    body(u)
    assert len(calls) == 2


def test_render_x10_differs(rcache):
    d, url, calls, _ = rcache
    f = d / "m.safetensors"
    write_st(f, [("w", W)])
    u = url + "/api/models/m/render.png?tensor=w"
    a = body(u)
    write_st(f, [("w", np.array(W) * 10)])
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert body(u) != a and len(calls) == 2


def test_render_sharded_shard_change(rcache):
    d, url, calls, _ = rcache
    write_st(d / "s1.safetensors", [("a", [1.0, 2.0])])
    write_st(d / "s2.safetensors", [("b", [5.0, 6.0])])
    (d / "m.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "s1.safetensors", "b": "s2.safetensors"}}))
    u = url + "/api/models/m/render.png?tensor=a"
    body(u)
    body(u)
    assert len(calls) == 1
    f = d / "s2.safetensors"
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    body(u)
    assert len(calls) == 2


def test_render_errors_not_cached(rcache):
    d, url, calls, srv = rcache
    f = d / "m.safetensors"
    f.write_bytes(b"garbage")
    base_u = url + "/api/models/m/render.png"
    assert status(base_u) == 422
    assert status(base_u + "?tensor=w") == 422
    write_st(f, [("w", W)])
    assert status(base_u) == 400
    assert status(base_u + "?tensor=nope") == 404
    assert len(calls) == 0 and len(srv.render_cache) == 0
    assert status(base_u + "?tensor=w") == 200 and len(calls) == 1


def test_render_stat_failure_still_error(rcache):
    d, url, calls, _ = rcache
    write_st(d / "m.safetensors", [("w", W)])
    (d / "m.safetensors").unlink()
    assert status(url + "/api/models/m/render.png?tensor=w") == 404


def test_render_cache_lru_unit():
    c = RenderCache(2)
    c.put(("p", 1, "a"), b"A")
    c.put(("p", 1, "b"), b"B")
    assert c.get(("p", 1, "a")) == b"A"  # refresh a
    c.put(("p", 1, "c"), b"C")
    assert c.get(("p", 1, "b")) is None
    assert c.get(("p", 1, "a")) == b"A" and c.get(("p", 1, "c")) == b"C"
    assert len(c) == 2


def test_render_cache_bound_on_server(rcache):
    d, url, calls, srv = rcache
    srv.render_cache.maxsize = 1
    write_st(d / "m.safetensors", [("w", W), ("v", W[0])])
    uw, uv = (url + f"/api/models/m/render.png?tensor={t}" for t in "wv")
    body(uw)
    body(uv)
    body(uw)
    assert len(calls) == 3 and len(srv.render_cache) == 1


def test_render_cache_threads(rcache):
    d, url, calls, _ = rcache
    write_st(d / "m.safetensors", [("w", W)])
    u = url + "/api/models/m/render.png?tensor=w"
    out = []
    ts = [threading.Thread(target=lambda: out.append(body(u))) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(out) == 8 and len(set(out)) == 1


def test_ext_id_404_when_stem_unique(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    write_st(d / "ok.safetensors", [("z", A)])
    srv, t, b = _serve(d)
    try:
        assert req(b + "/api/models/ok/tensors")[0] == 200
        for ext in ("ok.safetensors", "ok.gguf"):
            for ep in ("tensors", "shape?tensor=z", "render.png?tensor=z"):
                st, body, _ = req(b + f"/api/models/{ext}/{ep}")
                assert st == 404 and body == {"error": "unknown model"}
    finally:
        srv.shutdown()


def test_a_pair_both_ids_resolve(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    write_st(d / "a.safetensors", [("w", B)])
    write_gguf(d / "a.gguf", [("w", [2, 3], 0)])
    srv, t, b = _serve(d)
    try:
        assert sorted(m["id"] for m in req(b + "/api/models")[1]) == ["a.gguf", "a.safetensors"]
        for i in ("a.gguf", "a.safetensors"):
            assert req(b + f"/api/models/{i}/shape?tensor=w")[0] == 200
        assert req(b + "/api/models/a/shape?tensor=w")[0] == 404
    finally:
        srv.shutdown()


def _hdr(n):
    return b"GGUF" + struct.pack("<IQQ", 3, n, 0)


def _bad_files():
    huge_st = json.dumps({"t": {"dtype": "F32", "shape": [1 << 62, 1 << 62], "data_offsets": [0, 4]}}).encode()
    return {
        "e1.safetensors": b"",
        "t1.safetensors": struct.pack("<Q", 100) + b"{}",
        "h1.safetensors": struct.pack("<Q", len(huge_st)) + huge_st + b"\0" * 4,
        "e2.gguf": b"",
        "t2.gguf": b"GGUF\x03\x00",
        "h2.gguf": _hdr(1 << 62),
        "h3.gguf": _hdr(1 << 62)[:-8] + struct.pack("<QQ", 1 << 62, 1 << 62),
    }


def test_model_detail_and_errors(base):
    lst = {e["id"]: e for e in req(base + "/api/models")[1]}
    assert req(base + "/api/models/good")[:2] == (200, lst["good"])
    assert set(lst["good"]) == {"id", "name", "format", "tensor_count", "tensor_error_count"}
    st, body, _ = req(base + "/api/models/bad")
    assert st == 422 and body == {"error": lst["bad"]["error"]}
    for ep in ("shape", "shape?tensor=a", "render.png", "render.png?tensor=a"):
        st, b2, _ = req(base + f"/api/models/bad/{ep}")
        assert st == 422 and b2 == body, ep


def test_model_detail_unknown_no_file_access(base, monkeypatch):
    import builtins

    opened = []
    real = builtins.open
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (opened.append(str(f)), real(f, *a, **k))[1])
    for i in ("..%2f..%2fetc%2fpasswd", "%2e%2e", "nope"):
        st, body, _ = req(base + f"/api/models/{i}")
        assert st == 404 and "unknown model" in body["error"]
    assert not any("passwd" in o or "x.safetensors" in o for o in opened)


def test_malformed_files_fast_422(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    write_st(d / "ok.safetensors", [("z", A)])
    files = _bad_files()
    for n, raw in files.items():
        (d / n).write_bytes(raw)
    srv, t, b = _serve(d)
    try:
        for n in files:
            mid = n.rsplit(".", 1)[0]
            for ep in ("", "/shape", "/shape?tensor=t", "/render.png", "/render.png?tensor=t"):
                t0 = time.monotonic()
                st, body, _ = req(b + f"/api/models/{mid}{ep}")
                assert time.monotonic() - t0 < 1, (n, ep)
                assert st in (422, 404) and "error" in body, (n, ep, st, body)
                if ep in ("", "/shape", "/render.png"):
                    assert st == 422, (n, ep, st, body)
            t0 = time.monotonic()
            assert req(b + "/api/models")[0] == 200
            assert time.monotonic() - t0 < 1
    finally:
        srv.shutdown()


def test_mantel_endpoint(tmp_path):
    rng = np.random.default_rng(2)
    bench = {}
    for i in range(5):
        write_st(tmp_path / f"m{i}.safetensors", [
            ("model.embed_tokens.weight", rng.normal(0, 0.1 * (i + 1), (8, 8)))])
        bench[f"m{i}"] = {"zb": float(i * i), "ab": float(i)}
    (tmp_path / "benchmarks.json").write_text(json.dumps(bench))
    srv = make_server(tmp_path, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/api/analysis/mantel"
    try:
        def get():
            with urllib.request.urlopen(url) as r:
                return r.status, r.read(), r.headers
        st, body, _ = get()
        assert st == 200 and get()[1] == body
        rows = json.loads(body)
        assert [r["benchmark"] for r in rows] == ["ab", "zb"]
        for r in rows:
            assert -1 <= r["r"] <= 1 and 0 <= r["p_value"] <= 1
            assert r["permutations"] >= 999 and r["n"] == r["n_models"] == 5
            assert r["unreliable"] is True and r["metric"]
        # missing, then invalid
        (tmp_path / "benchmarks.json").unlink()
        st, body, _ = get()
        assert st == 200 and json.loads(body) == []
        (tmp_path / "benchmarks.json").write_text("[")
        st, body, h = get()
        assert st == 200 and h["X-Benchmarks-Warning"]
        assert json.loads(body) == []
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


# ---- concurrent render.png ----
@pytest.fixture
def pair(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    write_st(d / "good.safetensors", [("b", B), ("a", A)])
    servers = []
    for _ in range(2):
        srv = make_server(d, 0)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        servers.append((srv, t))
    yield [f"http://127.0.0.1:{s.server_address[1]}" for s, _ in servers]
    for srv, t in servers:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def _get_png(url):
    with urllib.request.urlopen(url, timeout=20) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def _fan_out(urls):
    out = [None] * len(urls)
    barrier = threading.Barrier(len(urls), timeout=10)

    def work(i):
        try:
            barrier.wait()
            out[i] = _get_png(urls[i])
        except Exception as e:  # reported in the main thread
            out[i] = e

    ts = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(len(urls))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert not any(t.is_alive() for t in ts)
    return out


def test_concurrent_render_same_tensor(base):
    url = f"{base}/api/models/good/render.png?tensor=b"
    res = _fan_out([url] * 8)
    for r in res:
        assert not isinstance(r, Exception), r
        assert r[0] == 200 and r[1] == "image/png"
        assert r[2].startswith(b"\x89PNG")
    assert len({r[2] for r in res}) == 1


def test_concurrent_render_mixed_tensors(pair):
    cold, warm = pair
    path = "/api/models/good/render.png?tensor="
    names = ["a", "b"] * 4
    res = _fan_out([cold + path + n for n in names])
    seq = {n: _get_png(warm + path + n) for n in "ab"}
    assert seq["a"][2] != seq["b"][2]
    for n, r in zip(names, res):
        assert not isinstance(r, Exception), r
        assert r[0] == 200 and r[1] == "image/png"
        assert r[2] == seq[n][2]


def test_render_missing_tensor_param(base):
    try:
        urllib.request.urlopen(f"{base}/api/models/good/render.png", timeout=20)
        raise AssertionError("expected 400")
    except urllib.error.HTTPError as e:
        assert e.code == 400
        data = json.loads(e.read())
    assert data["error"] == "missing tensor parameter"
    assert {"a", "b"} <= set(data["tensors"])


# ---- terrain cache (single-flight) ----
from model_viz.server import TerrainCache


@pytest.fixture
def terr(tmp_path, monkeypatch):
    d = tmp_path / "t"
    d.mkdir()
    calls = []
    delay = [0.0]
    lock = threading.Lock()
    real = srvmod.model_terrain

    def counting(p, progress=None):
        with lock:
            calls.append(p)
        time.sleep(delay[0])
        return real(p)

    monkeypatch.setattr(srvmod, "model_terrain", counting)
    srv = make_server(d, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield d, f"http://127.0.0.1:{srv.server_address[1]}", calls, delay
    srv.shutdown()
    srv.server_close()


def _fire(url, n=30):
    out, bar = [], threading.Barrier(n)

    def run():
        bar.wait()
        try:
            out.append((200, body(url)))
        except urllib.error.HTTPError as e:
            out.append((e.code, b""))

    ts = [threading.Thread(target=run) for _ in range(n)]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join(20)
    return out, time.perf_counter() - t0


def _w8(p, v=0.0):
    write_st(p, [("w", np.arange(64, dtype="f4").reshape(8, 8) + v)])


def test_terrain_single_flight(terr):
    d, url, calls, delay = terr
    _w8(d / "m.safetensors")
    delay[0] = 0.3
    out, _ = _fire(url + "/api/models/m/terrain")
    assert len(out) == 30 and {s for s, _ in out} == {200}
    assert len({b for _, b in out}) == 1 and len(calls) == 1


def test_terrain_30_parallel_fast(terr):
    d, url, calls, delay = terr
    _w8(d / "m.safetensors")
    out, dt = _fire(url + "/api/models/m/terrain")
    assert dt < 1.0 and {s for s, _ in out} == {200} and len({b for _, b in out}) == 1


def test_terrain_repeat_cache_hit(terr):
    d, url, calls, _ = terr
    _w8(d / "m.safetensors")
    assert body(url + "/api/models/m/terrain") == body(url + "/api/models/m/terrain")
    assert len(calls) == 1


def test_terrain_summary_keys(terr):
    d, url, calls, _ = terr
    write_st(d / "m.safetensors", [("model.layers.0.mlp.up_proj.weight", np.arange(1, 81, dtype="f4").reshape(8, 10)),
                                   ("model.layers.1.mlp.up_proj.weight", np.arange(1, 81, dtype="f4").reshape(8, 10))])
    for _ in range(2):
        b = json.loads(body(url + "/api/models/m/terrain"))
        assert set(b["summary"]) == {"median", "roughness", "depth_trend", "ridges", "steps", "norm_ridges"}
    assert len(calls) == 1


def test_terrain_rewrite_invalidates(terr):
    d, url, calls, _ = terr
    p = d / "m.safetensors"
    _w8(p)
    b1 = body(url + "/api/models/m/terrain")
    write_st(p, [("w", np.arange(80, dtype="f4").reshape(8, 10))])
    b2 = body(url + "/api/models/m/terrain")
    assert b1 != b2 and len(calls) == 2


def test_terrain_cache_bounded():
    c = TerrainCache(maxsize=2)
    for i in range(5):
        assert c.get_or_compute((f"p{i}", i), lambda i=i: {"i": i}) == {"i": i}
    assert len(c) <= 2 and c._flights == {}


def test_terrain_cache_error_propagates():
    c = TerrainCache()
    gate, started, res = threading.Event(), threading.Event(), []

    def bad():
        started.set()
        gate.wait(5)
        raise ValueError("boom")

    def run():
        try:
            c.get_or_compute(("k", 1), bad)
        except ValueError:
            res.append("err")

    ts = [threading.Thread(target=run) for _ in range(6)]
    ts[0].start()
    started.wait(5)
    for t in ts[1:]:
        t.start()
    time.sleep(0.2)
    gate.set()
    for t in ts:
        t.join(5)
    assert not any(t.is_alive() for t in ts) and len(res) == 6
    assert c._flights == {}
    assert c.get_or_compute(("k", 1), lambda: {"ok": 1}) == {"ok": 1}


def test_terrain_corrupt_422(terr):
    d, url, _, _ = terr
    (d / "bad.safetensors").write_bytes(struct.pack("<Q", 1 << 60) + b"{}")
    out, _ = _fire(url + "/api/models/bad/terrain", 10)
    assert {s for s, _ in out} == {422}


# ---- render.png width/height validation ----
def _ihdr(data):
    return struct.unpack(">II", data[16:24])


@pytest.fixture
def rdim(tmp_path):
    d = tmp_path / "rd"
    d.mkdir()
    write_st(d / "m.safetensors", [("w", W)])
    srv = make_server(d, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/api/models/m/render.png"
    srv.shutdown()
    srv.server_close()


def test_render_dim_constant_and_readme():
    assert srvmod.MAX_RENDER_DIM == 4096
    from pathlib import Path

    readme = (Path(__file__).parent.parent / "README.md").read_text()
    sec = readme.split("### Render endpoint")[1].split("\n## ")[0]
    assert "4096" in sec and "256x256" in sec


@pytest.mark.parametrize("q", ["width=99999999&height=99999999", "width=4097", "height=4097", "width=" + "9" * 50])
def test_render_dim_over_limit(rdim, q):
    st, b, _ = req(rdim + "?tensor=w&" + q)
    assert st == 400 and "4096" in b["error"]


@pytest.mark.parametrize("param", ["width", "height"])
@pytest.mark.parametrize("val", ["abc", "1.5", "", "0", "-1", "+5", "%205", "%D9%A3"])
def test_render_dim_invalid(rdim, param, val):
    st, b, _ = req(f"{rdim}?tensor=w&{param}={val}")
    assert st == 400 and "4096" in b["error"] and param in b["error"]


@pytest.mark.parametrize("q", ["", "&width=256&height=256", "&width=4096&height=4096", "&width=1"])
def test_render_dim_valid(rdim, q):
    st, data, h = raw(rdim + "?tensor=w" + q)
    assert st == 200 and h.get_content_type() == "image/png"
    w, ht = _ihdr(data)
    want = {"": (256, 256), "&width=256&height=256": (256, 256), "&width=4096&height=4096": (4096, 4096), "&width=1": (1, 256)}
    assert (w, ht) == want[q]


def test_render_dim_validated_first(rdim, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("ran before validation")

    monkeypatch.setattr(srvmod, "read_tensor", boom)
    monkeypatch.setattr(srvmod, "render_png", boom)
    st, b, _ = req(rdim + "?tensor=w&width=99999999")
    assert st == 400 and "4096" in b["error"]
    st, b, _ = req(rdim + "?width=99999999")
    assert st == 400 and b["error"] == "missing tensor parameter"


@pytest.mark.parametrize("bad", ["abc", "0", "99999", "-1", ""])
@pytest.mark.parametrize("dim", ["width", "height"])
def test_render_repeated_invalid_dim_400(rcache, bad, dim):
    d, url, calls, _ = rcache
    write_st(d / "m.safetensors", [("w", W)])
    u = url + "/api/models/m/render.png?tensor=w"
    for q in (f"&{dim}=10&{dim}={bad}", f"&{dim}={bad}&{dim}=10"):
        status, data, _ = req(u + q)
        assert status == 400 and data == {"error": f"{dim} must be an integer from 1 to 4096"}
    assert calls == []


@pytest.mark.parametrize("param", ["width", "height"])
@pytest.mark.parametrize("vals", [("1", "99999"), ("99999", "1"), ("abc", "5"), ("5", "abc"), ("5", "0"), ("5", ""), ("5", "+5")])
def test_render_dim_repeated_invalid(rdim, param, vals):
    q = "&".join(f"{param}={v}" for v in vals)
    st, b, _ = req(f"{rdim}?tensor=w&{q}")
    assert st == 400 and "4096" in b["error"] and param in b["error"]


@pytest.mark.parametrize("param", ["width", "height"])
def test_render_dim_repeated_valid(rdim, param):
    st, single, h = raw(f"{rdim}?tensor=w&{param}=256")
    st2, rep, h2 = raw(f"{rdim}?tensor=w&{param}=256&{param}=256")
    assert st == st2 == 200 and h2.get_content_type() == "image/png"
    assert _ihdr(single) == _ihdr(rep)


# --- /guide ---
import re as _re

from model_viz.guide import guide_example


def test_guide_page(base):
    st, b, h = raw(base + "/guide")
    assert st == 200 and h["Content-Type"].startswith("text/html")
    t = b.decode().lower()
    for w in ["tensor", "dequantized", "layer", "channel", "log10", "rms", "ridge", "rough", "slope",
              "step", "level", "purpose", "quantiz", "not a measure of capability or accuracy",
              "shape predicts ability is an open question, unreliable below 10 models"]:
        assert w in t, w
    assert t.count("<figcaption>") >= 3
    urls = _re.findall(r'<canvas class="terrain-gl"[^>]*data-terrain-url="([^"]+)"', t)
    assert len(urls) >= 3
    for u in urls:
        st, d, _ = req(base + u)
        assert st == 200 and len(d["heights"]) == len(d["layers"])
        assert all(len(r) == d["bins"] and all(math.isfinite(x) for x in r) for r in d["heights"])
    assert req(base + "/guide/examples/nope.json")[0] == 404


def test_guide_example_summaries():
    s = {n: guide_example(n)["summary"] for n in ("smooth", "ridge", "step")}
    assert len(s["ridge"]["ridges"]) == 1 and not s["ridge"]["steps"]
    assert len(s["step"]["steps"]) == 1 and not s["step"]["ridges"]
    assert not s["smooth"]["ridges"] and not s["smooth"]["steps"]


@pytest.mark.parametrize("path", ["/view", "/view/good", "/view/nope", "/view/bad", "/view/a/b",
                                  "/compare?a=good&b=good", "/compare?a=nope&b=good"])
def test_guide_link_everywhere(base, path):
    _, b, _ = raw(base + path)
    assert b'href="/guide"' in b


def test_guide_link_empty_dir(tmp_path):
    srv = make_server(tmp_path, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        _, b, _ = raw(f"http://127.0.0.1:{srv.server_address[1]}/view")
        assert b'href="/guide"' in b
    finally:
        srv.shutdown(); srv.server_close(); t.join(5)


@pytest.fixture
def layered(tmp_path):
    d = tmp_path / "lm"
    d.mkdir()
    write_st(d / "lay.safetensors", [("model.layers.0.self_attn.q_proj.weight", B),
                                     ("model.layers.2.mlp.up_proj.weight", B)])
    write_st(d / "nolay.safetensors", [("a", A)])
    (d / "bad.safetensors").write_bytes(struct.pack("<Q", 1 << 60) + b"{}")
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()
    t.join(5)


@pytest.mark.parametrize("q", ["abc", "-1", "", "1.5", "99", "9" * 40])
@pytest.mark.parametrize("m", ["GET", "HEAD"])
def test_view_layer_invalid(layered, q, m):
    st, h, b = _http(layered, m, f"/view/lay?layer={q}")
    assert st == 400 and h["content-type"].startswith("text/html")
    if m == "GET":
        assert "valid layers: 0\u20132".encode() in b


def test_view_layer_valid(layered):
    for p in ("/view/lay", "/view/lay?layer=0", "/view/lay?layer=1", "/view/lay?layer=2"):
        assert _http(layered, "GET", p)[0] == 200


def test_view_layer_no_layers_is_400(layered):
    # Documented behaviour: a model without layers rejects any ?layer= with 400.
    for q in ("0", "abc", ""):
        st, _, b = _http(layered, "GET", f"/view/nolay?layer={q}")
        assert st == 400 and b"no layers" in b
    assert _http(layered, "GET", "/view/nolay")[0] == 200


def test_view_layer_error_order(layered):
    assert _http(layered, "GET", "/view/nope?layer=abc")[0] == 404
    assert _http(layered, "GET", "/view/bad?layer=abc")[0] == 422


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("qs", ["layer=0&layer=x", "layer=x&layer=0", "layer=0&layer=2&layer=x",
                                "layer=0&layer=99", "layer=2&layer=7"])
def test_view_layer_repeated_invalid_is_400(layered, method, qs):
    assert _http(layered, method, f"/view/lay?{qs}")[0] == 400


def test_view_layer_repeated_invalid_message(layered):
    st, _, b = _http(layered, "GET", "/view/lay?layer=0&layer=x")
    assert st == 400 and b"Invalid layer" in b


@pytest.mark.parametrize("qs", ["layer=1", "layer=1&layer=1"])
def test_view_layer_repeated_valid(tmp_path, qs):
    d = tmp_path / "m"
    d.mkdir()
    write_st(d / "lay.safetensors", [(f"model.layers.{i}.w", A) for i in range(3)])
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        st, _, b = _http(f"http://127.0.0.1:{srv.server_address[1]}", "GET", f"/view/lay?{qs}")
        assert st == 200 and b"model.layers.1." in b and b"model.layers.0." not in b
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def test_layer_first_value_wins(tmp_path):
    # When every repeated value is valid, the first one wins (200); any invalid one is 400.
    d = tmp_path / "m"
    d.mkdir()
    write_st(d / "lay.safetensors", [(f"model.layers.{i}.w", A) for i in range(3)])
    srv = make_server(d, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        u = f"http://127.0.0.1:{srv.server_address[1]}/view/lay"
        with urllib.request.urlopen(u + "?layer=2&layer=0") as r:
            h = r.read().decode()
        assert "model.layers.2." in h and "model.layers.0." not in h
        assert "Layer 2" in h and 'href="/view/lay#scope-tensor"' in h
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


# --- undecodable dtype (issue 162) ---
def _undec_dir(d):
    from goal.synth import write_safetensors_raw
    write_safetensors_raw(d / "m.safetensors", [
        ("ok", "F32", (2, 2), np.arange(4, dtype="<f4").tobytes()),
        ("odd", "U16", (8,), struct.pack("<8H", *range(8)))])
    bad = json.dumps({"t": {"dtype": "U16", "shape": [8], "data_offsets": [0, 99]}}).encode()
    (d / "corrupt.safetensors").write_bytes(struct.pack("<Q", len(bad)) + bad + b"\0" * 16)


def test_undecodable_endpoints(tmp_path):
    d = tmp_path / "models"
    d.mkdir()
    _undec_dir(d)
    cache = tmp_path / "cache"
    for _ in range(2):  # second round: fresh server, same disk cache
        srv = make_server(d, 0, cache_dir=cache)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            for _ in range(2):
                st, rows, _h = req(base + "/api/models/m/tensors")
                assert st == 200
                assert "mean" in rows[0]
                assert set(rows[1]) == {"name", "dtype", "shape", "error"}
            st, models, _h = req(base + "/api/models")
            m = next(x for x in models if x["id"] == "m")
            assert "error" not in m and m["tensor_count"] == 2
            c = next(x for x in models if x["id"] == "corrupt")
            assert "error" in c
            assert req(base + "/api/models/corrupt/tensors")[0] == 422
            st, shape, _h = req(base + "/api/models/m/shape")
            assert st == 200 and "odd" not in json.dumps(shape)
            assert 400 <= req(base + "/api/models/m/shape?tensor=odd")[0] < 500
            assert 400 <= req(base + "/api/models/m/render.png?tensor=odd")[0] < 500
            with urllib.request.urlopen(base + "/api/models/m/render.png?tensor=ok") as r:
                assert r.read(4) == b"\x89PNG"
        finally:
            srv.shutdown()
            srv.server_close()


def test_undecodable_fingerprint_terrain_analysis(tmp_path):
    from goal.synth import write_safetensors_raw
    from model_viz.fingerprint import model_fingerprint
    from model_viz.terrain import model_terrain
    from model_viz.jobs import counted_tensors
    from model_viz.readers import tensor_headers
    from tests.test_terrain import hf
    named = hf()
    ents = [(n, "F32", a.shape, np.asarray(a, "<f4").tobytes()) for n, a in named]
    plain, odd = tmp_path / "p.safetensors", tmp_path / "o.safetensors"
    write_safetensors_raw(plain, ents)
    write_safetensors_raw(odd, ents[:3] + [("model.layers.0.mlp.up_proj.weight", "U16", (16, 8), b"\0" * 256)] + ents[3:])
    assert model_fingerprint(odd) == model_fingerprint(plain)
    assert model_terrain(odd) == model_terrain(plain)
    assert len(counted_tensors(tensor_headers(odd, decodable_only=True))) == len(counted_tensors(tensor_headers(plain)))
    from model_viz.analysis import _model_summary
    d_odd, n_odd = _model_summary(odd)
    d_plain, n_plain = _model_summary(plain)
    assert d_odd and d_odd == d_plain and n_odd == n_plain
