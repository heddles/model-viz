import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from model_viz.analysis import load_benchmarks, pearson, spearman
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
        by = {r["benchmark"]: r for r in rows}
        assert by["q"]["n"] == 3 and by["q"]["pearson"] == pytest.approx(1.0)
        assert by["q"]["spearman"] == pytest.approx(1.0)
        assert by["c"]["n"] == 4 and by["c"]["pearson"] is None
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(base + "/api/analysis/correlation", method="POST"))
        assert e.value.code == 405
        (tmp_path / "benchmarks.json").unlink()
        st, body = _get(base + "/api/analysis/correlation")
        assert st == 200 and body["rows"] == []
        assert "benchmarks.json" in body["reason"] and "missing" in body["reason"]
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
        q = {r["benchmark"]: r for r in rows}["q"]
        assert q["n"] == 3 and q["pearson"] == pytest.approx(1.0)
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)
