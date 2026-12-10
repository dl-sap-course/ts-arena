"""Every starter fits and predicts on synthetic regular and irregular tasks on CPU within seconds."""

import time
from pathlib import Path

import numpy as np
import pytest

from tsarena import loop, store

STARTERS = Path(__file__).resolve().parents[1] / "starters"
NAMES = ["constant", "dlinear", "patchtst", "mtan"]


@pytest.fixture(scope="module")
def tasks(tmp_path_factory):
    root = tmp_path_factory.mktemp("tasks")
    return {"regular": store.make_synthetic_task(root, "syn_reg", "regular", missing=0.1),
            "irregular": store.make_synthetic_task(root, "syn_irr", "irregular")}


@pytest.mark.parametrize("regime", ["regular", "irregular"])
@pytest.mark.parametrize("name", NAMES)
def test_fit_predict(tasks, tmp_path, name, regime):
    td = tasks[regime]
    budget = 2.0
    t = time.monotonic()
    st = loop.fit(td, STARTERS / name, tmp_path / "ck", seed=0, budget_s=budget)
    assert time.monotonic() - t < budget * 1.2 + 1.5
    assert st["budget_used_s"] <= budget * 1.1 + 0.5
    assert st["steps"] > 0 and np.isfinite(st["best_val_wql"]) and st["params"] > 0
    assert (tmp_path / "ck" / "best.pt").exists() and (tmp_path / "ck" / "train_stats.json").exists()
    p = loop.predict(td, STARTERS / name, tmp_path / "ck", tmp_path / "out", seed=0)
    pred = store.read_pred(p)
    spec = store.read_spec(td)
    ctx = store.read_split(td, "test_ctx")
    if regime == "regular":
        n = len(ctx["x"])
        assert pred["quantiles"].shape == (n, int(spec.horizon), spec.n_channels, 9)
    else:
        assert pred["quantiles"].shape == (int(ctx["q_off"][-1]), 9)
    assert np.isfinite(pred["quantiles"]).all()
    assert pred["window_hash"] == store.read_handle(td)["window_hash"]
    assert p.parent.name == store.read_handle(td)["task_id"]


@pytest.mark.parametrize("name", ["dlinear", "mtan"])
def test_deterministic_same_seed(tasks, tmp_path, name):
    td = tasks["irregular"] if name == "mtan" else tasks["regular"]
    a = loop.fit(td, STARTERS / name, tmp_path / "a", seed=3, budget_s=60, max_steps=15)
    b = loop.fit(td, STARTERS / name, tmp_path / "b", seed=3, budget_s=60, max_steps=15)
    assert a["steps"] == b["steps"] == 15
    assert a["best_val_wql"] == b["best_val_wql"]
    pa = store.read_pred(loop.predict(td, STARTERS / name, tmp_path / "a", tmp_path / "oa", seed=3))
    pb = store.read_pred(loop.predict(td, STARTERS / name, tmp_path / "b", tmp_path / "ob", seed=3))
    np.testing.assert_array_equal(pa["quantiles"], pb["quantiles"])
