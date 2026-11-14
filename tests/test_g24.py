"""Header-only page, terrain status/progress, disk cache across restarts, contiguous reads."""

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from model_viz import jobs as jobsmod
from model_viz import server as srvmod
from model_viz import terrain as T
from model_viz.gguf_quant import GgufValues
from model_viz.readers import Bf16Values, read_gguf, read_values, tensor_headers
from model_viz.server import build_parser, make_server
from tests.test_fingerprint import write_st
from tests.test_readers import build_gguf
from tests.test_terrain import hf
from tests.test_distances import q8


def start(d, cache):
    s = make_server(d, 0, cache_dir=cache)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_address[1]}"


def stop(s):
    s.shutdown()
    s.server_close()


def fetch(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def jget(url):
    st, b = fetch(url)
    return st, json.loads(b)


@pytest.fixture
def env(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    write_st(d / "m.safetensors", hf())
    s, url = start(d, tmp_path / "cache")
    yield d, url, s, tmp_path / "cache"
    stop(s)


def boom(*a, **k):
    raise AssertionError("must not be called")


def test_view_is_header_only(env, monkeypatch):
    d, url, s, _ = env
    for name in ("read_gguf", "read_safetensors", "_load_rows"):
        monkeypatch.setattr(srvmod, name, boom)
    monkeypatch.setattr("model_viz.readers.read_values", boom)
    monkeypatch.setattr("model_viz.readers._stats_chunks", boom)
    st, body = fetch(url + "/view/m")
    body = body.decode()
    assert st == 200 and "<img src=" not in body
    assert "model.embed_tokens.weight" in body and "render.png" in body
    assert '<details class="layer-group"' not in body  # no per-tensor sections on the model page; the explorer loads lazily


def test_status_never_starts_work(env, monkeypatch):
    d, url, s, _ = env
    monkeypatch.setattr(srvmod, "model_terrain", boom)
    monkeypatch.setattr("model_viz.jobs.model_terrain", boom)
    monkeypatch.setattr("model_viz.readers.read_values", boom)
    for _ in range(2):
        st, j = jget(url + "/api/models/m/terrain/status")
        assert st == 200 and set(j) == {"state", "done", "total"}
        assert j["state"] == "missing" and j["done"] == 0 and j["total"] == 8
    assert jget(url + "/api/models/nope/terrain/status")[0] == 404


def test_status_ready_after_terrain(env):
    d, url, s, _ = env
    st, t = jget(url + "/api/models/m/terrain")
    assert st == 200
    st, j = jget(url + "/api/models/m/terrain/status")
    assert j["state"] == "ready" and j["done"] == j["total"] > 0


def test_status_bad_file(env):
    d, url, s, _ = env
    (d / "bad.safetensors").write_bytes(b"\x01" * 3)
    assert jget(url + "/api/models/bad/terrain/status") == (200, {"state": "error", "done": 0, "total": 0})


def test_status_mid_compute_and_other_requests(env, monkeypatch):
    d, url, s, _ = env
    gate, started = threading.Event(), threading.Event()
    real = srvmod.model_terrain

    def slow(path, progress=None):
        progress(0, 3)
        progress(1, 3)
        started.set()
        gate.wait(10)
        return real(path, progress=progress)

    monkeypatch.setattr(srvmod, "model_terrain", slow)
    out = {}
    th = threading.Thread(target=lambda: out.update(r=jget(url + "/api/models/m/terrain")))
    th.start()
    assert started.wait(10)
    st, j = jget(url + "/api/models/m/terrain/status")
    assert j["state"] == "computing" and 0 <= j["done"] <= j["total"] and j["done"] == 1
    assert jget(url + "/api/models")[0] == 200
    gate.set()
    th.join(10)
    assert out["r"][0] == 200
    assert jget(url + "/api/models/m/terrain/status")[1]["state"] == "ready"


def test_error_then_retry(env, monkeypatch):
    d, url, s, _ = env
    monkeypatch.setattr(srvmod, "model_terrain", lambda p, progress=None: (_ for _ in ()).throw(OSError("disk")))
    assert fetch(url + "/api/models/m/terrain")[0] == 422
    assert jget(url + "/api/models/m/terrain/status")[1]["state"] == "error"
    monkeypatch.undo()
    assert fetch(url + "/api/models/m/terrain")[0] == 200
    assert jget(url + "/api/models/m/terrain/status")[1]["state"] == "ready"


def test_restart_serves_from_disk(env, monkeypatch, tmp_path):
    d, url, s, cache = env
    _, t1 = fetch(url + "/api/models/m/terrain")
    _, f1 = fetch(url + "/api/models/m/fingerprint")
    _, r1 = fetch(url + "/api/models/m/tensors")
    s2, url2 = start(d, cache)
    try:
        monkeypatch.setattr(srvmod, "model_terrain", boom)
        monkeypatch.setattr(srvmod, "model_fingerprint", boom)
        monkeypatch.setattr(srvmod, "read_safetensors", boom)
        monkeypatch.setattr("model_viz.readers.read_values", boom)
        assert jget(url2 + "/api/models/m/terrain/status")[1]["state"] == "ready"
        assert fetch(url2 + "/api/models/m/terrain")[1] == t1
        assert fetch(url2 + "/api/models/m/fingerprint")[1] == f1
        assert fetch(url2 + "/api/models/m/tensors")[1] == r1
    finally:
        stop(s2)


def test_corrupt_and_changed_file(env, tmp_path):
    d, url, s, cache = env
    _, t1 = fetch(url + "/api/models/m/terrain")
    for p in (cache / "terrain").glob("*.json"):
        p.write_bytes(p.read_bytes()[:20])
    s2, url2 = start(d, cache)
    try:
        assert fetch(url2 + "/api/models/m/terrain")[1] == t1
        write_st(d / "m.safetensors", hf(hidden=8, layers=3))
        st, b = jget(url2 + "/api/models/m/terrain")
        assert st == 200 and b["layers"] == [0, 1, 2]
    finally:
        stop(s2)


def test_cache_dir_option(tmp_path):
    assert build_parser().parse_args(["--models-dir", "x", "--cache-dir", str(tmp_path)]).cache_dir == tmp_path
    assert build_parser().parse_args(["--models-dir", "x"]).cache_dir is None


def test_sharded_headers_and_status(tmp_path):
    from tests.test_sharded import make_sharded

    make_sharded(tmp_path)
    idx = tmp_path / "m.safetensors.index.json"
    assert [(n, tuple(sh)) for n, _, sh in tensor_headers(idx)] == [("a", (2,)), ("c", (2, 2)), ("b", (1,))]
    s, url = start(tmp_path, tmp_path / "c")
    try:
        assert jget(url + "/api/models/m/terrain/status")[1]["state"] == "missing"
        assert fetch(url + "/view/m")[0] == 200
    finally:
        stop(s)


def test_headers_match_stats_rows(tmp_path):
    write_st(tmp_path / "a.safetensors", hf())
    rows = [(r["name"], r["dtype"], tuple(r["shape"])) for r in __import__("model_viz.readers", fromlist=["x"]).read_safetensors(tmp_path / "a.safetensors")]
    assert tensor_headers(tmp_path / "a.safetensors") == rows
    g = tmp_path / "g.gguf"
    g.write_bytes(build_gguf([("w", [4, 3], 0, np.arange(12, dtype="<f4"))]))
    assert tensor_headers(g) == [("w", "F32", (3, 4))]
    assert [(r["name"], r["dtype"], tuple(r["shape"])) for r in read_gguf(g)] == tensor_headers(g)


def test_terrain_progress(tmp_path):
    p = tmp_path / "a.safetensors"
    write_st(p, hf())
    calls = []
    t = T.model_terrain(p, progress=lambda d, n: calls.append((d, n)))
    total = len(T.counted_tensors(tensor_headers(p)))
    assert calls[0] == (0, total) and calls[-1] == (total, total) and total == 8
    assert [c[0] for c in calls] == sorted(c[0] for c in calls)
    assert t == T.model_terrain(p)


def _gguf_model(tmp_path, kind):
    rng = np.random.default_rng(5)
    h = 32
    ts = []
    if kind == "Q8_0":
        enc = lambda a: q8(a)  # noqa: E731
        code = 8
    else:
        enc = lambda a: a.astype("<f4")  # noqa: E731
        code = 0
    ts.append(("token_embd.weight", [h, 20], code, enc(rng.normal(size=(20, h)))))
    for L in range(2):
        for nm, shp in (("attn_q", (h, h)), ("ffn_up", (2 * h, h)), ("ffn_down", (h, 2 * h))):
            ts.append((f"blk.{L}.{nm}.weight", [shp[1], shp[0]], code, enc(rng.normal(size=shp))))
    p = tmp_path / f"{kind}.gguf"
    p.write_bytes(build_gguf(ts))
    return p


@pytest.mark.parametrize("kind", ["Q8_0", "F32"])
def test_take_free_gguf(tmp_path, monkeypatch, kind):
    p = _gguf_model(tmp_path, kind)
    ref_t = T.model_terrain(p)
    ref_rows = list(read_gguf(p))
    monkeypatch.setattr(GgufValues, "take", boom)
    assert np.allclose(T.model_terrain(p, chunk=300)["heights"], ref_t["heights"])
    assert T.model_terrain(p) == ref_t
    assert list(read_gguf(p)) == ref_rows


def test_take_free_bf16_and_read_span(tmp_path, monkeypatch):
    import struct

    arr = np.random.default_rng(1).normal(size=(8, 8)).astype("<f4")
    bits = (arr.view("<u4") >> 16).astype("<u2")
    f = tmp_path / "b.safetensors"
    h = json.dumps({"model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [8, 8], "data_offsets": [0, 128]},
                    "model.embed_tokens.weight": {"dtype": "BF16", "shape": [8, 8], "data_offsets": [128, 256]}}).encode()
    f.write_bytes(struct.pack("<Q", len(h)) + h + bits.tobytes() * 2)
    ref = T.model_terrain(f)
    monkeypatch.setattr(Bf16Values, "take", boom)
    assert T.model_terrain(f) == ref
    (_, _, v), *_ = list(read_values(f))
    full = np.asarray(v)
    assert np.array_equal(v.read_span(5, 40), full[5:40])


def test_read_span_matches_take(tmp_path):
    p = _gguf_model(tmp_path, "Q8_0")
    for _, _, v in read_values(p):
        full = np.asarray(v)
        for lo, hi in ((0, 7), (5, 70), (33, v.size), (v.size - 1, v.size)):
            assert np.array_equal(v.read_span(lo, hi), full[lo:hi])
        assert np.array_equal(v.take(np.arange(3, 90)), full[3:90])


def test_channel_sumsq_equals_old_take(tmp_path):
    from model_viz.fingerprint import _gather

    p = _gguf_model(tmp_path, "Q8_0")
    for name, shape, v in read_values(p):
        if len(shape) < 2:
            continue
        axis = len(shape) - 1
        new = T.channel_sumsq(v, shape, axis, chunk=100)
        old = np.zeros(shape[axis])
        post = 1
        n = v.size
        step = max(1, 100 // post) * post
        for lo in range(0, n, step):
            x = np.nan_to_num(np.asarray(_gather(v, np.arange(lo, min(n, lo + step))), dtype=np.float64)).reshape(-1, post)
            g = lo // post + np.arange(x.shape[0])
            old += np.bincount(g % shape[axis], weights=(x * x).sum(1), minlength=shape[axis])
        assert np.allclose(new, old)


def test_terrain_cell_no_reread(env, monkeypatch):
    d, url, s, cache = env
    st, t = jget(url + "/api/models/m/terrain")
    assert "_cells" not in t
    st, c = jget(url + "/api/models/m/terrain/cell?layer=0&bin=1")
    assert st == 200 and set(c) == {"layer", "bin", "channels", "height", "tensors"}
    assert abs(sum(x["share"] for x in c["tensors"]) - 1) < 1e-9
    sh = [x["share"] for x in c["tensors"]]
    assert sh == sorted(sh, reverse=True)
    monkeypatch.setattr(srvmod, "model_terrain", boom)
    monkeypatch.setattr(jobsmod, "model_terrain", boom)
    monkeypatch.setattr("model_viz.readers.read_values", boom)
    assert jget(url + "/api/models/m/terrain/cell?layer=0&bin=1")[1] == c
    s2, url2 = start(d, cache)
    try:
        assert jget(url2 + "/api/models/m/terrain/cell?layer=0&bin=1")[1] == c
    finally:
        stop(s2)


@pytest.mark.parametrize("q", ["layer=99&bin=0", "layer=0&bin=64", "layer=0&bin=8", "layer=x&bin=0",
                               "layer=0&bin=1.5", "layer=0&bin=-1", "layer=0", ""])
def test_terrain_cell_404(env, q):
    d, url, s, cache = env
    assert fetch(url + "/api/models/m/terrain/cell?" + q)[0] == 404


def test_terrain_js_references_cell(env):
    d, url, s, cache = env
    st, b = fetch(url + "/static/terrain.js")
    assert st == 200 and b"terrain/cell" in b
