"""Builds the public tasks from the local originals; skips when the data directory is missing.
Window counts are the reference counts of the published protocols."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tsarena import store
from tsarena.tasks import fetch, registry

DATA = Path(os.environ.get("TSARENA_TEST_DATA", "data"))

EXPECTED = {
    "p3_physionet2012": ({"train": 9703, "val": 1079, "test": 1199}, 36, 512),
    "p3_ushcn": ({"train": 901, "val": 101, "test": 112}, 5, 512),
    "p3_activity": ({"train": 949, "val": 193, "test": 218}, 12, 512),
    "ltsf_etth1_96_96": ({"train": 8449, "val": 2785, "test": 349}, 7, 1024),
    "ltsf_ettm1_96_96": ({"train": 34369, "val": 11425, "test": 1429}, 7, 1024),
    "ltsf_weather_96_96": ({"train": 36696, "val": 5175, "test": 1306}, 21, 2048),
}


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    if not DATA.is_dir():
        pytest.skip(f"no local data at {DATA}")
    r = tmp_path_factory.mktemp("raw")
    try:
        fetch.fetch(None, r, from_dir=DATA)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    return r


@pytest.mark.parametrize("task_id", list(EXPECTED))
def test_public_task_counts(raw, tmp_path, task_id):
    n, C, max_obs = EXPECTED[task_id]
    d = registry.build(task_id, raw, tmp_path)
    h = json.loads((d / "handle.json").read_text())
    spec = store.read_spec(d)
    assert h["n_windows"] == n and spec.n_channels == C and spec.max_obs_per_window == max_obs
    assert h["window_hash"] == store.window_hash(store.read_split(d, "test_ctx"))
    st = store.read_stats(d)
    assert st["mean"].shape == (C,) and np.all(st["std"] > 0)
    if spec.regime == "irregular":
        ctx = store.read_split(d, "test_ctx")
        assert np.all(ctx["ctx_t"] <= 0) and np.all(ctx["q_t"] >= 0)
        assert "target" not in ctx


def test_bridge_builds_deterministically(raw, tmp_path):
    a = registry.build("bridge_etth2", raw, tmp_path / "a")
    b = registry.build("bridge_etth2", raw, tmp_path / "b")
    ha, hb = (json.loads((x / "handle.json").read_text()) for x in (a, b))
    assert ha["split_hashes"] == hb["split_hashes"]
