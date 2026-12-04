"""Prediction-file validation and end-to-end scoring on synthetic tasks."""

import numpy as np
import pytest

from tsarena import score, store
from tsarena.score import ScoreError


def _task(tmp_path, regime="regular", **kw):
    return store.make_synthetic_task(tmp_path / "tasks", "t", regime, **kw)


def _shape(d):
    if store.read_spec(d).regime == "regular":
        return store.read_split(d, "test_targets")["y"].shape
    return (int(store.read_split(d, "test_ctx")["q_off"][-1]),)


def _write(tmp_path, d, q, whash=None):
    return store.write_pred(tmp_path / "out", "t", 0, q, whash or store.read_handle(d)["window_hash"])


@pytest.mark.parametrize("regime", ["regular", "irregular"])
def test_end_to_end_hand_written(tmp_path, regime):
    d = _task(tmp_path, regime)
    # perfect point forecast repeated over levels: WQL = MSE = 0
    if regime == "regular":
        st = store.read_stats(d)
        y = store.read_split(d, "test_targets")["y"]
        yz = (y - st["mean"]) / st["std"]
    else:
        st = store.read_stats(d)
        c = store.read_split(d, "test_ctx")["q_c"]
        yz = (store.read_split(d, "test_targets")["target"] - st["mean"][c]) / st["std"][c]
    q = np.repeat(yz[..., None], 9, -1).astype(np.float32)
    r = score.score_task(d, _write(tmp_path, d, q))
    assert r["wql"] < 1e-5 and r["mse"] < 1e-10 and r["crossing_share"] == 0
    assert r["n_windows"] == len(store.read_split(d, "test_ctx")["q_off" if regime == "irregular" else "x"]) - (regime == "irregular")
    # a shifted forecast: point WQL equals the mean absolute error (levels average to 0.5)
    r2 = score.score_task(d, _write(tmp_path, d, q + 0.5))
    assert abs(r2["wql"] - 0.5) < 1e-5 and abs(r2["mse"] - 0.25) < 1e-5
    # flat [N_targets, 9] layout is accepted too
    r3 = score.score_task(d, _write(tmp_path, d, q.reshape(-1, 9) + 0.5))
    assert r3["wql"] == r2["wql"]
    # the constant forecast is a finite, positive reference
    assert 0 < score.const_forecast_wql(d) < 10


def test_window_hash_mismatch_raises(tmp_path):
    d = _task(tmp_path)
    q = np.zeros((*_shape(d), 9), np.float32)
    with pytest.raises(ScoreError, match="window_hash"):
        score.score_task(d, _write(tmp_path, d, q, whash="0" * 64))


def test_bad_shape_levels_missing(tmp_path):
    d = _task(tmp_path)
    s = _shape(d)
    with pytest.raises(ScoreError, match="shape"):
        score.score_task(d, _write(tmp_path, d, np.zeros((s[0] - 1, *s[1:], 9), np.float32)))
    with pytest.raises(ScoreError, match="missing"):
        score.score_task(d, tmp_path / "nope.npz")
    p = tmp_path / "lv.npz"
    np.savez(p, quantiles=np.zeros((*s, 9), np.float32), levels=np.linspace(0.05, 0.95, 9).astype(np.float32),
             window_hash=np.array(store.read_handle(d)["window_hash"].encode(), dtype="S64"))
    with pytest.raises(ScoreError, match="levels"):
        score.score_task(d, p)


def test_nonfinite_patch_and_fail(tmp_path):
    d = _task(tmp_path, n_windows=200)
    s = _shape(d)
    assert s[0] >= 100
    q = np.zeros((*s, 9), np.float32)
    q[3, 0, 0, 2] = np.nan  # one window of >= 100: patched with the constant forecast
    r = score.score_task(d, _write(tmp_path, d, q))
    assert r["patched_windows"] == 1 and np.isfinite(r["wql"])
    q[5:8] = np.inf  # 4 windows > 1%
    with pytest.raises(ScoreError, match="non-finite"):
        score.score_task(d, _write(tmp_path, d, q))


def test_sorting_never_increases_pinball(tmp_path):
    rng = np.random.default_rng(0)
    for _ in range(200):
        m = int(rng.integers(1, 50))
        q = rng.standard_normal((9, m)) * rng.uniform(0.1, 3)
        y = rng.standard_normal(m) * rng.uniform(0.1, 3)
        assert np.all(score.wql(np.sort(q, 0), y) <= score.wql(q, y) + 1e-12)
    # and the scorer sorts, reporting crossings
    d = _task(tmp_path)
    q = rng.standard_normal((*_shape(d), 9)).astype(np.float32)
    r = score.score_task(d, _write(tmp_path, d, q))
    rs = score.score_task(d, _write(tmp_path, d, np.sort(q, -1)))
    assert r["crossing_share"] > 0.9 and rs["crossing_share"] == 0
    assert r["wql"] == pytest.approx(rs["wql"], rel=1e-12)


def test_regular_nan_targets_masked(tmp_path):
    d = _task(tmp_path, missing=0.2)
    st = store.read_stats(d)
    y = store.read_split(d, "test_targets")["y"]
    assert np.isnan(y).any()
    yz = np.nan_to_num((y - st["mean"]) / st["std"])
    r = score.score_task(d, _write(tmp_path, d, np.repeat(yz[..., None], 9, -1).astype(np.float32)))
    assert np.isfinite(r["wql"]) and r["wql"] < 1e-5


def test_clipping_flagged(tmp_path):
    d = _task(tmp_path)
    q = np.zeros((*_shape(d), 9), np.float32)
    q[0, 0, 0, -1] = 1e9
    r = score.score_task(d, _write(tmp_path, d, q))
    assert r["clipped_values"] == 1 and np.isfinite(r["wql"])
