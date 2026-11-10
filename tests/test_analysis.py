import json
import logging
import math
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from model_viz.analysis import (
    bh_qvalues,
    correlations,
    descriptors,
    load_benchmarks,
    partial_pearson,
    pearson,
    spearman,
    t_pvalue,
)
from model_viz.server import make_server
from tests.test_server import write_st


def test_load_benchmarks(tmp_path):
    assert load_benchmarks(tmp_path) == {}
    f = tmp_path / "benchmarks.json"
    f.write_text("garbage")
    assert load_benchmarks(tmp_path) == {}
    f.write_text("[]")
    assert load_benchmarks(tmp_path) == {}
    f.write_text('{"a": {"x": 1, "y": true, "z": "s", "n": NaN, "i": Infinity, "f": 2.5}, "b": {"x": true}, "c": 3}')
    assert load_benchmarks(tmp_path) == {"a": {"x": 1, "f": 2.5}}
    f.write_text(" " * 2_000_000 + "{}")
    assert load_benchmarks(tmp_path) == {}


def test_pearson_spearman():
    assert pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert pearson([1, 2, 3], [5, 5, 5]) is None
    assert spearman([1, 2, 2, 3], [1, 2, 2, 3]) == pytest.approx(1.0)
    assert spearman([1, 2, 2, 4], [4, 3, 3, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, 3, 4], [1, 4, 9, 100]) == pytest.approx(1.0)


def _get(url):
    with urllib.request.urlopen(url) as r:
        return r.status, json.loads(r.read())


def _get_h(url):
    with urllib.request.urlopen(url) as r:
        return r.status, json.loads(r.read()), r.headers


def _serve(tmp_path):
    srv = make_server(tmp_path, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, t, f"http://127.0.0.1:{srv.server_address[1]}/api/analysis/correlation"


def _stop(srv, t):
    srv.shutdown()
    srv.server_close()
    t.join(5)


@pytest.mark.parametrize("kind,reason", [
    ("[", "benchmarks.json is not valid JSON"),
    ("[]", "benchmarks.json top level must be an object"),
    ("big", "benchmarks.json too large"),
    ("dir", "benchmarks.json unreadable"),
])
def test_file_problem_warns(tmp_path, caplog, kind, reason):
    f = tmp_path / "benchmarks.json"
    if kind == "big":
        f.write_text(" " * 2_000_000 + "{}")
    elif kind == "dir":
        f.mkdir()
    else:
        f.write_text(kind)
    caplog.set_level(logging.INFO)
    srv, t, url = _serve(tmp_path)
    try:
        st, body, hd = _get_h(url)
    finally:
        _stop(srv, t)
    assert st == 200 and body == []
    assert hd["X-Benchmarks-Warning"] == reason
    recs = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(recs) == 1
    msg = recs[0].getMessage()
    assert "benchmarks.json" in msg and reason in msg


def test_missing_logs_info(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    srv, t, url = _serve(tmp_path)
    try:
        _get_h(url)
    finally:
        _stop(srv, t)
    assert len(caplog.records) == 1 and "not found" in caplog.records[0].getMessage()


def _models(tmp_path):
    for k, sc in {"m3": 1.0, "m4": 2.0, "m5": 4.0}.items():
        write_st(tmp_path / f"{k}.safetensors", [("a", np.array([-sc, sc, -sc, sc]))])


def test_skipped_scores_one_warning(tmp_path, caplog):
    _models(tmp_path)
    (tmp_path / "benchmarks.json").write_text(
        '{"m0":5,"m1":{"x":"a"},"m2":{"x":NaN},"m3":{"q":1},"m4":{"q":2},"m5":{"q":3}}')
    caplog.set_level(logging.INFO)
    srv, t, url = _serve(tmp_path)
    try:
        st, body, hd = _get_h(url)
    finally:
        _stop(srv, t)
    assert st == 200 and body[0]["n"] == 3
    assert hd.get("X-Benchmarks-Warning") is None
    assert len(caplog.records) == 1 and caplog.records[0].levelno == logging.WARNING


def test_valid_file_silent(tmp_path, caplog):
    _models(tmp_path)
    (tmp_path / "benchmarks.json").write_text('{"m3":{"q":1},"m4":{"q":2},"m5":{"q":3}}')
    caplog.set_level(logging.DEBUG)
    srv, t, url = _serve(tmp_path)
    try:
        st, body, hd = _get_h(url)
    finally:
        _stop(srv, t)
    assert st == 200 and len(body) >= 1
    assert hd.get("X-Benchmarks-Warning") is None
    assert [r for r in caplog.records if r.name.startswith("model_viz")] == []


def test_endpoint(tmp_path):
    scales = {"m1": 1.0, "m2": 2.0, "m3": 4.0, "m4": 3.0}
    for k, s in scales.items():
        write_st(tmp_path / f"{k}.safetensors", [("a", np.array([-s, s, -s, s])), ("b", np.array([0, 2 * s]))])
    (tmp_path / "bad.safetensors").write_bytes(b"x")
    scores = {"m1": {"q": 10, "c": 1}, "m2": {"q": 20, "c": 1}, "m3": {"q": 40, "c": 1}, "bad": {"q": 1, "c": 2}, "m4": {"c": 1}}
    (tmp_path / "benchmarks.json").write_text(json.dumps(scores))
    srv = make_server(tmp_path, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        st, rows = _get(base + "/api/analysis/correlation")
        assert st == 200
        assert isinstance(rows, list)
        by = {r["benchmark"]: r for r in rows if r["descriptor"] == "std"}
        assert by["q"]["n"] == 3 and by["q"]["pearson"] == pytest.approx(1.0)
        assert by["q"]["spearman"] == pytest.approx(1.0)
        assert by["c"]["n"] == 4 and by["c"]["pearson"] is None
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(base + "/api/analysis/correlation", method="POST"))
        assert e.value.code == 405
        (tmp_path / "benchmarks.json").unlink()
        st, body, hd = _get_h(base + "/api/analysis/correlation")
        assert st == 200 and body == []
        assert hd["X-Benchmarks-Warning"] == "benchmarks.json not found"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def test_load_benchmarks_huge_int_ignored(tmp_path):
    from model_viz.analysis import load_benchmarks
    (tmp_path / "benchmarks.json").write_text('{"m":{"a":1' + "0" * 400 + ',"b":2}}')
    assert load_benchmarks(tmp_path) == {"m": {"b": 2.0}}


def test_endpoint_nan_model(tmp_path):
    for k, sc in {"m1": 1.0, "m2": 2.0, "m3": 4.0}.items():
        write_st(tmp_path / f"{k}.safetensors", [("a", np.array([-sc, sc, -sc, sc])), ("b", np.array([0, 2 * sc]))])
    write_st(tmp_path / "nan.safetensors", [("a", np.array([np.nan, np.nan, np.inf, np.nan])), ("b", np.array([np.nan, np.nan]))])
    scores = {"m1": {"q": 10}, "m2": {"q": 20}, "m3": {"q": 40}, "nan": {"q": 5}}
    (tmp_path / "benchmarks.json").write_text(json.dumps(scores))
    srv = make_server(tmp_path, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        st, rows = _get(f"http://127.0.0.1:{srv.server_address[1]}/api/analysis/correlation")
        assert st == 200
        q = {r["benchmark"]: r for r in rows if r["descriptor"] == "std"}["q"]
        assert q["n"] == 3 and q["pearson"] == pytest.approx(1.0)
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def _mk(tmp_path, name, a, b):
    p = tmp_path / f"{name}.safetensors"
    write_st(p, [("a", np.array(a, dtype=float)), ("b", np.array(b, dtype=float))])
    return p


def _rows(rows, d):
    return [r for r in rows if r["descriptor"] == d]


def test_new_descriptor_rows(tmp_path):
    arrs = {
        "m1": [0, 0, 0, 2], "m2": [0, 0, 2, 2], "m3": [0, 2, 2, 2], "m4": [2, 2, 2, 2],
    }
    paths = [_mk(tmp_path, k, v, [1, 1]) for k, v in arrs.items()]
    d = descriptors(paths[0])
    assert d["l2_norm"] == pytest.approx((2.0 + math.sqrt(2)) / 2)
    assert d["zero_fraction"] == pytest.approx(0.375)
    assert descriptors(paths[3])["zero_fraction"] == 0.0
    scores = {"m1": {"q": 1}, "m2": {"q": 2}, "m3": {"q": 3}, "m4": {"q": 4}}
    rows = correlations(paths, scores)
    l2 = _rows(rows, "l2_norm")[0]
    xs = [descriptors(p)["l2_norm"] for p in paths]
    assert l2["n"] == 4
    assert l2["pearson"] == pytest.approx(float(np.corrcoef(xs, [1, 2, 3, 4])[0, 1]))
    assert l2["spearman"] == pytest.approx(1.0)
    zf = _rows(rows, "zero_fraction")[0]
    assert zf["n"] == 4 and zf["spearman"] == pytest.approx(-1.0)
    assert zf["pearson"] == pytest.approx(-1.0)


def test_row_order_and_keys(tmp_path):
    paths = [_mk(tmp_path, f"m{i}", [0, i, 2 * i, 5], [1, i]) for i in range(1, 5)]
    scores = {p.stem: {"z": i, "a": 10 - i * i} for i, p in enumerate(paths)}
    rows = correlations(paths, scores)
    assert [(r["descriptor"], r["benchmark"]) for r in rows] == [
        (d, b) for d in ("std", "l2_norm", "zero_fraction", "kurtosis") for b in ("a", "z")
    ]
    for r in rows:
        assert set(r) == {
            "descriptor", "benchmark", "pearson", "spearman", "n",
            "p_value", "q_value", "partial_pearson", "unreliable",
        }


def test_fewer_than_three_omitted(tmp_path):
    paths = [_mk(tmp_path, f"m{i}", [0, i], [i, 1]) for i in range(1, 4)]
    assert correlations(paths[:2], {"m1": {"q": 1}, "m2": {"q": 2}}) == []
    scores = {"m1": {"q": 1}, "m2": {"q": 2}, "m3": {}}
    assert correlations(paths, scores) == []


def test_constant_descriptor_null_strict_json(tmp_path):
    for i in range(1, 4):
        _mk(tmp_path, f"m{i}", [i, 2 * i], [1, 1 + 2 * i])
    (tmp_path / "benchmarks.json").write_text(json.dumps({f"m{i}": {"q": i} for i in range(1, 4)}))
    srv = make_server(tmp_path, 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/api/analysis/correlation"
        with urllib.request.urlopen(url) as r:
            body = r.read()

        def boom(c):
            raise AssertionError(c)

        rows = json.loads(body, parse_constant=boom)
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)
    zf = _rows(rows, "zero_fraction")[0]
    assert zf["n"] == 3 and zf["pearson"] is None and zf["spearman"] is None
    assert _rows(rows, "std")[0]["pearson"] == pytest.approx(1.0)


def test_unreadable_per_descriptor(tmp_path):
    paths = [_mk(tmp_path, f"m{i}", [0, i, i, i], [i, 1]) for i in range(1, 4)]
    paths.append(_mk(tmp_path, "nan", [np.nan, np.nan, 0, 0], [np.nan, np.nan]))
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"x")
    paths.append(bad)
    scores = {p.stem: {"q": i} for i, p in enumerate(paths)}
    rows = correlations(paths, scores)
    assert _rows(rows, "std")[0]["n"] == 3
    assert _rows(rows, "l2_norm")[0]["n"] == 3
    assert _rows(rows, "zero_fraction")[0]["n"] == 4


def test_ids_for_paths(tmp_path):
    from model_viz.analysis import ids_for_paths

    ps = [tmp_path / n for n in ("u.gguf", "b.gguf", "b.safetensors", "a.gguf", "a.gguf.safetensors")]
    assert sorted(ids_for_paths(ps)) == sorted(
        ["u", "b.gguf", "b.safetensors", "a", "a.gguf.safetensors"])


def test_correlations_same_stem_pair_uses_ids(tmp_path):
    from tests.test_server import write_gguf

    b_st = _mk(tmp_path, "b", [1, 2, 3], [4, 5, 7])
    b_gg = tmp_path / "b.gguf"
    write_gguf(b_gg)
    c = _mk(tmp_path, "c", [2, 4, 9], [1, 1, 2])
    d = _mk(tmp_path, "d", [5, 1, 1], [3, 8, 2])
    models = [b_st, b_gg, c, d]
    bench = {"c": {"x": 1.0}, "d": {"x": 2.0}}
    bare = dict(bench, b={"x": 3.0})
    assert correlations(models, bare) == correlations(models, bench) == []
    sep = dict(bench, **{"b.safetensors": {"x": 3.0}})
    assert [r["n"] for r in correlations(models, sep) if r["benchmark"] == "x"]
    assert all(r["n"] == 3 for r in correlations(models, sep))
    both = dict(sep, **{"b.gguf": {"x": 4.0}})
    assert all(r["n"] in (3, 4) for r in correlations(models, both))


def test_t_pvalue_known():
    assert t_pvalue(0.5, 3) == pytest.approx(2 / 3, abs=1e-9)
    # df=3: p = 1 - (2/pi) * (atan(u) + u/(1+u^2)), u = t/sqrt(3)
    t = 0.8 * math.sqrt(3 / (1 - 0.64))
    u = t / math.sqrt(3)
    want = 1 - 2 / math.pi * (math.atan(u) + u / (1 + u * u))
    assert t_pvalue(0.8, 5) == pytest.approx(want, rel=1e-9)
    assert t_pvalue(-0.8, 5) == pytest.approx(want, rel=1e-9)
    assert t_pvalue(0.0, 6) == pytest.approx(1.0)
    assert t_pvalue(1.0, 6) == 0.0
    assert t_pvalue(0.5, 2) is None
    assert t_pvalue(None, 9) is None


def test_bh_qvalues():
    assert bh_qvalues([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    q = bh_qvalues([0.01, None, 0.04, 0.03, 0.005])
    assert q[1] is None
    assert q[0] == pytest.approx(0.02)
    assert bh_qvalues([0.9, 0.95]) == [0.95, 0.95]
    assert bh_qvalues([]) == []


def test_partial_pearson_confound():
    z = [1, 2, 3, 4, 5, 6, 7, 8]
    nx = [0.3, -0.2, 0.1, -0.4, 0.4, -0.1, 0.2, -0.3]
    ny = [0.3, 0.3, -0.3, -0.3, 0.3, 0.3, -0.3, -0.3]
    x = [a + b for a, b in zip(z, nx)]
    y = [a + b for a, b in zip(z, ny)]
    assert pearson(x, y) > 0.95
    assert abs(partial_pearson(x, y, z)) < 0.5
    y2 = [a + b for a, b in zip(z, nx)]
    assert partial_pearson(x, y2, z) > 0.99
    assert partial_pearson(x[:4], y[:4], z[:4]) is None
    assert partial_pearson(x, y, [1] * 8) is None


def test_kurtosis_descriptor(tmp_path):
    p = tmp_path / "k.safetensors"
    write_st(p, [("a", np.array([-1, -1, 1, 1], dtype=float))])
    assert descriptors(p)["kurtosis"] == pytest.approx(1.0)
    p = tmp_path / "k2.safetensors"
    v = np.array([0, 0, 0, 2, 5, 1], dtype=float)
    write_st(p, [("a", v), ("c", np.array([1, 1], dtype=float))])  # c: <4 values, skipped
    d = v - v.mean()
    assert descriptors(p)["kurtosis"] == pytest.approx(np.mean(d**4) / np.mean(d**2) ** 2)
    p = tmp_path / "k3.safetensors"
    write_st(p, [("a", np.array([2, 2, 2, 2], dtype=float))])
    assert "kurtosis" not in descriptors(p)


def test_kurtosis_chunked(tmp_path, monkeypatch):
    from model_viz import readers

    rng = np.random.default_rng(0)
    p = tmp_path / "c.safetensors"
    write_st(p, [("a", rng.normal(size=1000))])
    one = list(readers.read_kurtosis(p))
    monkeypatch.setattr(readers, "STATS_CHUNK", 7)
    many = list(readers.read_kurtosis(p))
    assert many[0][0] == (1000,)
    assert many[0][1] == pytest.approx(one[0][1], rel=1e-9)


def _set(tmp_path, n):
    paths = [_mk(tmp_path, f"m{i}", [0, i, 2 * i + (i % 3), 5], [1, i, i * i]) for i in range(1, n + 1)]
    scores = {p.stem: {"z": (i * 7) % 5 + i, "a": 10 - i * i} for i, p in enumerate(paths)}
    return correlations(paths, scores)


def test_unreliable_and_stats_fields(tmp_path):
    small = _set(tmp_path / "s" if (tmp_path / "s").mkdir() is None else tmp_path, 4)
    assert small and all(r["unreliable"] is True for r in small)
    assert all(r["partial_pearson"] is None for r in small)
    big_dir = tmp_path / "b"
    big_dir.mkdir()
    big = _set(big_dir, 10)
    assert all(r["unreliable"] is False and r["n"] == 10 for r in big)
    for r in big:
        if r["p_value"] is not None:
            assert 0 <= r["p_value"] <= 1
            assert r["p_value"] <= r["q_value"] <= 1
        json.dumps(r, allow_nan=False)


# ---- Mantel (G23) ----
from model_viz.analysis import mantel_rows, mantel_test  # noqa: E402


def _mk_models(tmp_path, n, scores):
    rng = np.random.default_rng(1)
    bench = {}
    for i in range(n):
        write_st(tmp_path / f"m{i:02d}.safetensors", [
            ("model.embed_tokens.weight", rng.normal(0, 0.1 * (i + 1), (8, 8))),
            ("model.layers.0.self_attn.q_proj.weight", rng.normal(0, 0.1 * (i + 1), (8, 8))),
        ])
        if scores[i] is not None:
            bench[f"m{i:02d}"] = {"b": scores[i]}
    return bench


def _paths(tmp_path):
    return sorted(tmp_path.glob("*.safetensors"))


def test_mantel_test_unit():
    pts = np.random.default_rng(0).normal(size=(8, 3))
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    r, p = mantel_test(d, d, permutations=999)
    assert r == pytest.approx(1.0)
    assert p == pytest.approx(1 / 1000)
    q = np.random.default_rng(5).normal(size=(8, 3))
    d2 = np.linalg.norm(q[:, None] - q[None], axis=2)
    r2, p2 = mantel_test(d, d2, permutations=999)
    assert -1 <= r2 <= 1 and p2 > 0.05
    assert mantel_test(d, np.ones((8, 8))) == (None, None)
    assert mantel_test(d[:2, :2], d[:2, :2]) == (None, None)
    assert mantel_test(d, d2, permutations=999) == (r2, p2)


def test_mantel_rows_correlated(tmp_path):
    bench = _mk_models(tmp_path, 10, [float(i) for i in range(10)])
    rows = mantel_rows(_paths(tmp_path), {"x": {}, **bench})
    assert len(rows) == 1
    row = rows[0]
    assert row["r"] > 0.6 and row["p_value"] < 0.05
    assert row["n"] == row["n_models"] == 10 and row["permutations"] >= 999
    assert row["unreliable"] is False
    assert mantel_rows(_paths(tmp_path), bench) == rows


def test_mantel_rows_uncorrelated(tmp_path):
    order = [5, 2, 8, 0, 9, 3, 7, 1, 6, 4]
    bench = _mk_models(tmp_path, 10, [float(o) for o in order])
    rows = mantel_rows(_paths(tmp_path), bench)
    assert rows[0]["p_value"] > 0.05


def test_mantel_few_and_constant_and_only_scored(tmp_path):
    bench = _mk_models(tmp_path, 5, [1.0, 2.0, None, None, None])
    assert mantel_rows(_paths(tmp_path), bench) == []
    bench = _mk_models(tmp_path, 5, [1.0, 2.0, 3.0, None, None])
    assert mantel_rows(_paths(tmp_path), bench) == []
    bench = _mk_models(tmp_path, 5, [1.0, 1.0, 1.0, 2.0, None])
    assert mantel_rows(_paths(tmp_path), bench)[0]["n_models"] == 4
    bench = _mk_models(tmp_path, 5, [3.0] * 5)
    row = mantel_rows(_paths(tmp_path), bench)[0]
    assert row["r"] is None and row["p_value"] is None and row["reason"]


def test_mantel_unreadable_model(tmp_path):
    bench = _mk_models(tmp_path, 4, [1.0, 2.0, 4.0, 8.0])
    (tmp_path / "bad.safetensors").write_bytes(b"garbage")
    bench["bad"] = {"b": 3.0}
    row = mantel_rows(_paths(tmp_path), bench)[0]
    assert row["n_models"] == 4
