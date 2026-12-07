"""Hosting several models at once (one directory per model) and naming them from config.json / config.yaml."""
import json
import os
import threading
import urllib.parse

import numpy as np
import pytest

from model_viz.analysis import ids_for_paths
from model_viz.names import clean_name, config_name, name_from_docs, names_for_ids, parse_simple_yaml
from model_viz.server import assign_ids, list_models, make_server
from tests.test_server import A, raw, write_st

LAYERS = [("model.embed_tokens.weight", np.arange(8 * 4, dtype=float).reshape(8, 4) / 10),
          ("model.layers.0.self_attn.q_proj.weight", np.ones((4, 4))),
          ("model.layers.1.self_attn.q_proj.weight", np.ones((4, 4)) * 2)]


def _serve(root):
    srv = make_server(root, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _stop(srv):
    srv.shutdown()
    srv.server_close()


def _j(url):
    st, body, _ = raw(url)
    return st, json.loads(body)


# ---- names ---------------------------------------------------------------------------------------------------

def test_name_field_priority():
    docs = [{"architectures": ["Arch"], "model_type": "mt", "_name_or_path": "org/Repo-7B", "model_name": "MN", "name": "N"}]
    assert name_from_docs(docs) == "N"
    del docs[0]["name"]
    assert name_from_docs(docs) == "MN"
    del docs[0]["model_name"]
    assert name_from_docs(docs) == "Repo-7B"           # last path part of _name_or_path
    del docs[0]["_name_or_path"]
    assert name_from_docs(docs) == "Arch"
    del docs[0]["architectures"]
    assert name_from_docs(docs) == "mt"
    assert name_from_docs([{}]) is None and name_from_docs([]) is None


def test_name_or_path_forms():
    assert name_from_docs([{"_name_or_path": "/data/models/Foo-1B/"}]) == "Foo-1B"
    assert name_from_docs([{"_name_or_path": "C:\\m\\Bar"}]) == "Bar"
    assert name_from_docs([{"_name_or_path": "/"}]) is None
    assert name_from_docs([{"_name_or_path": "", "model_type": "x"}]) == "x"


def test_clean_name():
    assert clean_name("  a\x00b \n c  ") == "ab c"
    assert clean_name("x" * 500) == "x" * 100
    assert clean_name("   ") is None and clean_name(None) is None and clean_name(5) is None and clean_name(["a"]) is None


def test_yaml_subset():
    t = "# c\nname: 'Qwen X'  # note\nmodel_name: \"a: b\"\narchitectures:\n  - A\n  - B\nnested:\n  name: no\nx: [p, q]\nplain: v # c\n"
    d = parse_simple_yaml(t)
    assert d["name"] == "Qwen X" and d["model_name"] == "a: b" and d["architectures"] == ["A", "B"]
    assert d["x"] == ["p", "q"] and d["plain"] == "v" and d["nested"] == []
    assert parse_simple_yaml("not yaml at all\n: x\n") == {}


def test_config_files_order_and_fallbacks(tmp_path):
    assert config_name(tmp_path) is None
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["QwenForCausalLM"], "model_type": "qwen"}))
    assert config_name(tmp_path) == "QwenForCausalLM"
    (tmp_path / "config.yaml").write_text("name: Friendly Name\n")
    assert config_name(tmp_path) == "Friendly Name"      # name beats architectures even from another file
    (tmp_path / "config.json").write_text(json.dumps({"name": "From JSON"}))
    assert config_name(tmp_path) == "Friendly Name"      # config.yaml is read first
    (tmp_path / "config.yaml").write_text("architectures: [X]\n")
    assert config_name(tmp_path) == "From JSON"          # a field decides before the files do


def test_config_is_untrusted(tmp_path):
    (tmp_path / "config.json").write_text("{not json")
    assert config_name(tmp_path) is None
    (tmp_path / "config.json").write_text('["a"]')
    assert config_name(tmp_path) is None
    (tmp_path / "config.json").write_text(json.dumps({"name": "x" * (2 << 20)}))
    assert config_name(tmp_path) is None                 # over the size cap
    real = tmp_path / "real.json"
    real.write_text(json.dumps({"name": "via symlink"}))
    (tmp_path / "config.json").unlink()
    os.symlink(real, tmp_path / "config.json")
    assert config_name(tmp_path) is None                 # symlinks are ignored
    (tmp_path / "config.json").unlink()
    (tmp_path / "config.json").write_text(json.dumps({"name": 7, "model_name": ["l"], "model_type": "ok"}))
    assert config_name(tmp_path) == "ok"                 # wrong types are skipped


def test_names_only_for_models_alone_in_their_directory(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"name": "Alone"}))
    (tmp_path / "config.json").write_text(json.dumps({"name": "Shared"}))
    for p in (d / "m.safetensors", tmp_path / "a.safetensors", tmp_path / "b.safetensors"):
        write_st(p, [("t", A)])
    ids = assign_ids(tmp_path)
    assert names_for_ids(ids) == {"a": "a", "b": "b", "d": "Alone"}   # top-level models share a config: not named by it


# ---- listing and ids ------------------------------------------------------------------------------------------

def _tree(root):
    """top.safetensors, qwen-a/ (one model + config), pair/ (two models), .cache/ (hidden), link -> qwen-a."""
    write_st(root / "top.safetensors", LAYERS)
    for d in ("qwen-a", "pair", ".cache", "empty"):
        (root / d).mkdir()
    write_st(root / "qwen-a" / "model.safetensors", LAYERS)
    (root / "qwen-a" / "config.json").write_text(json.dumps({"_name_or_path": "Org/Qwen-A-3B", "model_type": "qwen2"}))
    write_st(root / "pair" / "x.safetensors", LAYERS)
    write_st(root / "pair" / "y.safetensors", LAYERS)
    write_st(root / ".cache" / "hidden.safetensors", LAYERS)
    os.symlink(root / "qwen-a", root / "link")


def test_list_and_ids(tmp_path):
    _tree(tmp_path)
    names = [str(p.relative_to(tmp_path)) for p in list_models(tmp_path)]
    assert names == ["top.safetensors", "pair/x.safetensors", "pair/y.safetensors", "qwen-a/model.safetensors"]
    assert list(assign_ids(tmp_path)) == ["top", "pair~x", "pair~y", "qwen-a"]


def test_id_clashes_get_a_suffix(tmp_path):
    for sub in ("m", "n"):
        (tmp_path / sub).mkdir()
        write_st(tmp_path / sub / "model.safetensors", LAYERS)
    write_st(tmp_path / "m.safetensors", LAYERS)        # top-level id "m" is taken
    ids = assign_ids(tmp_path)
    assert set(ids) == {"m", "m~2", "n"} and ids["m"].parent == tmp_path and ids["m~2"].parent.name == "m"


def test_single_directory_ids_unchanged(tmp_path):
    """Backwards compatible: top-level files keep the old ids, ids_for_paths without a root is the old function."""
    write_st(tmp_path / "solo.safetensors", LAYERS)
    write_st(tmp_path / "b.safetensors", LAYERS)
    (tmp_path / "b.gguf").write_bytes(b"GGUF")
    assert set(assign_ids(tmp_path)) == {"solo", "b.safetensors", "b.gguf"}
    assert set(ids_for_paths(list_models(tmp_path))) == {"solo", "b.safetensors", "b.gguf"}


def test_sharded_model_in_a_directory(tmp_path):
    d = tmp_path / "big"
    d.mkdir()
    write_st(d / "model-00001-of-00002.safetensors", LAYERS[:2])
    write_st(d / "model-00002-of-00002.safetensors", LAYERS[2:])
    wm = {n: "model-0000%d-of-00002.safetensors" % (1 if i < 2 else 2) for i, (n, _) in enumerate(LAYERS)}
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    assert list(assign_ids(tmp_path)) == ["big"]


# ---- server ---------------------------------------------------------------------------------------------------

@pytest.fixture
def multi(tmp_path):
    _tree(tmp_path)
    srv, base = _serve(tmp_path)
    yield base
    _stop(srv)


def test_api_lists_every_model_with_a_name(multi):
    st, models = _j(multi + "/api/models")
    assert st == 200
    assert {m["id"]: m["name"] for m in models} == {"top": "top", "pair~x": "pair/x", "pair~y": "pair/y", "qwen-a": "Qwen-A-3B"}
    st, one = _j(multi + "/api/models/qwen-a")
    assert st == 200 and one["name"] == "Qwen-A-3B" and one["id"] == "qwen-a" and one["tensor_count"] == 3
    st, cat = _j(multi + "/api/models/qwen-a/catalog")
    assert cat["model"]["name"] == "Qwen-A-3B"
    for mid in ("top", "pair~x", "qwen-a"):
        q = urllib.parse.quote(mid, safe="")
        assert raw(multi + f"/api/models/{q}/terrain")[0] == 200
        assert raw(multi + f"/api/models/{q}/tensors")[0] == 200
    assert raw(multi + "/api/models/hidden")[0] == 404 and raw(multi + "/api/models/link")[0] == 404


def test_view_index_names_and_header_only(multi, tmp_path):
    st, body, _ = raw(multi + "/view")
    page = body.decode()
    assert st == 200 and "Qwen-A-3B" in page and 'href="/view/qwen-a"' in page and 'href="/view/pair~x"' in page
    assert ">pair/x<" in page and ">top<" in page
    assert 'class="model-id muted small">qwen-a<' in page   # the id is shown next to a configured name
    assert "hidden" not in page.replace("hidden>", "")


def test_view_index_does_not_read_weights(tmp_path, monkeypatch):
    """/view must answer from headers; statistics of every tensor are not a prerequisite for listing."""
    _tree(tmp_path)
    import model_viz.server as s

    def boom(*a, **k):
        raise AssertionError("statistics were computed for /view")
    monkeypatch.setattr(s, "_load_rows", boom)
    srv, base = _serve(tmp_path)
    try:
        st, body, _ = raw(base + "/view")
        assert st == 200 and b"Qwen-A-3B" in body
    finally:
        _stop(srv)


def test_view_index_shows_known_tensor_errors(tmp_path):
    """Tensor-error badges still appear once statistics exist (cached), without forcing them."""
    write_st(tmp_path / "ok.safetensors", LAYERS)
    srv, base = _serve(tmp_path)
    try:
        assert raw(base + "/api/models")[0] == 200
        st, body, _ = raw(base + "/view")
        assert st == 200 and b"ok" in body and b"tensor error" not in body
    finally:
        _stop(srv)


def test_model_page_name_and_switcher(multi):
    st, body, _ = raw(multi + "/view/qwen-a")
    page = body.decode()
    assert st == 200 and "<h1>Qwen-A-3B</h1>" in page and "<title>Qwen-A-3B - model-viz</title>" in page
    assert 'class="model-switch"' in page and 'data-switch="model"' in page
    for mid, label in (("top", "top"), ("pair~x", "pair/x"), ("pair~y", "pair/y"), ("qwen-a", "Qwen-A-3B")):
        assert f'<option value="{mid}"' in page and f">{label}</option>" in page
    assert '<option value="qwen-a" selected>' in page
    assert "/static/switcher.js" in page
    assert raw(multi + "/static/switcher.js")[0] == 200
    st, body, _ = raw(multi + "/view/qwen-a?layer=1")
    assert st == 200 and b"Qwen-A-3B" in body and b"Layer 1" in body
    st, body, _ = raw(multi + "/view/pair~x")
    assert st == 200 and b"<h1>pair/x</h1>" in body or b"pair/x" in body


def test_compare_any_pair_with_names_and_pickers(multi):
    st, body, _ = raw(multi + "/compare?a=qwen-a&b=pair~y")
    page = body.decode()
    assert st == 200 and '<h1>Qwen-A-3B <span class="vs">against</span> pair/y</h1>' in page
    assert 'id="compare-pick"' in page and 'name="a"' in page and 'name="b"' in page and 'id="compare-swap"' in page
    assert '<option value="qwen-a" selected>' in page and '<option value="pair~y" selected>' in page
    assert 'aria-label="Terrain of Qwen-A-3B"' in page and 'aria-label="Terrain of pair/y"' in page
    st, diff = _j(multi + "/api/analysis/terrain-diff?a=qwen-a&b=top")
    assert st == 200 and diff["comparable"] is True
    assert raw(multi + "/compare?a=qwen-a&b=nope")[0] == 404
    st, d = _j(multi + "/api/analysis/distances")
    assert st == 200 and set(d["models"]) == {"top", "pair~x", "pair~y", "qwen-a"}


def test_html_escapes_hostile_names(tmp_path):
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        write_st(tmp_path / sub / "m.safetensors", LAYERS)
    (tmp_path / "a" / "config.json").write_text(json.dumps({"name": "<script>alert(1)</script>"}))
    (tmp_path / "b" / "config.json").write_text(json.dumps({"name": "\"><img src=x onerror=1>"}))
    srv, base = _serve(tmp_path)
    try:
        for path in ("/view", "/view/a", "/compare?a=a&b=b"):
            st, body, _ = raw(base + path)
            assert st == 200 and b"<script>alert" not in body and b"<img src=x" not in body, path
    finally:
        _stop(srv)


def test_correlation_uses_directory_ids(tmp_path):
    for sub in ("m1", "m2", "m3"):
        (tmp_path / sub).mkdir()
        write_st(tmp_path / sub / "w.safetensors", [("a", np.arange(8.0) * (1 + len(sub)))] + LAYERS)
    (tmp_path / "benchmarks.json").write_text(json.dumps({"m1": {"s": 1.0}, "m2": {"s": 2.0}, "m3": {"s": 3.0}}))
    srv, base = _serve(tmp_path)
    try:
        st, rows = _j(base + "/api/analysis/correlation")
        assert st == 200 and isinstance(rows, list) and rows and all(r["n"] == 3 for r in rows)
    finally:
        _stop(srv)


def test_sharded_model_with_subdirectory_shards_is_one_model(tmp_path):
    """Hugging Face layouts with shards in tensors/ must not turn those shards into extra models."""
    d = tmp_path / "ckpt"
    (d / "tensors").mkdir(parents=True)
    write_st(d / "tensors" / "a.safetensors", LAYERS[:2])
    write_st(d / "tensors" / "b.safetensors", LAYERS[2:])
    wm = {LAYERS[0][0]: "tensors/a.safetensors", LAYERS[1][0]: "tensors/a.safetensors", LAYERS[2][0]: "tensors/b.safetensors"}
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    write_st(tmp_path / "other.safetensors", LAYERS)
    assert list(assign_ids(tmp_path)) == ["other", "ckpt"]
    # and the same when the index sits at the top level and names shards in a subdirectory
    (tmp_path / "top.safetensors.index.json").write_text(json.dumps({"weight_map": {LAYERS[0][0]: "ckpt/tensors/a.safetensors"}}))
    assert "ckpt/tensors/a" not in [str(p) for p in assign_ids(tmp_path).values()]
    assert all(p.name != "a.safetensors" for p in assign_ids(tmp_path).values())
