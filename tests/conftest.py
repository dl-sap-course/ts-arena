"""Shared test setup: no update check over the network, and no writes to your real cache folder."""

import pytest


@pytest.fixture(autouse=True)
def _no_update_check(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("TSARENA_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path_factory.mktemp("cache")))
