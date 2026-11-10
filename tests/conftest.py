import pytest


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("MODEL_VIZ_CACHE", str(tmp_path_factory.mktemp("mvcache")))
