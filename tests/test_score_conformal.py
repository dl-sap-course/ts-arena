"""Split-conformal +CP quantiles: coverage on synthetic Gaussian data and the task-level helper."""

import numpy as np

from tsarena import conformal, score, store


def test_regular_coverage_matches_levels():
    rng = np.random.default_rng(0)
    N, H, C = 2000, 4, 2
    sig = np.array([0.5, 2.0])[None, None] * (1 + np.arange(H))[None, :, None]
    pv = rng.standard_normal((N, H, C))
    yv = pv + sig * rng.standard_normal((N, H, C))
    off = conformal.fit_regular(pv, yv)
    pt = rng.standard_normal((N, H, C))
    yt = pt + sig * rng.standard_normal((N, H, C))
    q = conformal.apply_regular(pt, off)
    for i, tau in enumerate(conformal.LEVELS):
        assert abs((yt <= q[..., i]).mean() - tau) < 0.03
    assert 0.75 <= conformal.coverage(q, yt) <= 0.85
    assert np.all(np.diff(q, axis=-1) >= 0)


def test_irregular_coverage_and_pooled_fallback():
    rng = np.random.default_rng(1)
    M, C = 6000, 3
    c = rng.integers(0, C, M)
    c[c == 2] = 0  # channel 2 has no validation residuals: pooled fallback
    sig = np.array([1.0, 0.3, 1.0])
    pv = rng.standard_normal(M)
    yv = pv + sig[c] * rng.standard_normal(M)
    off = conformal.fit_irregular(pv, yv, c, C)
    ct = rng.integers(0, 2, M)
    pt = rng.standard_normal(M)
    yt = pt + sig[ct] * rng.standard_normal(M)
    q = conformal.apply_irregular(pt, ct, off)
    assert 0.76 <= conformal.coverage(q, yt) <= 0.84
    assert np.isfinite(off[2]).all()


def test_conformalize_task_scores(tmp_path):
    d = store.make_synthetic_task(tmp_path, "t", "regular", n_windows=80)
    vt = conformal.val_targets(d)["y"]
    st = store.read_stats(d)
    x = store.read_split(d, "test_ctx")["x"]
    xz = (x - st["mean"]) / st["std"]
    H = int(store.read_spec(d).horizon)
    # last-value point forecasts on val and test
    va = store.read_split(d, "val")
    L = int(store.read_spec(d).context_length)
    vz = (va["values"] - st["mean"]) / st["std"]
    pv = np.stack([np.repeat(vz[s + L - 1][None], H, 0) for s in va["starts"]])
    pt = np.repeat(xz[:, -1:], H, 1)
    q = conformal.conformalize(d, pv, pt)
    p_cp = store.write_pred(tmp_path / "o", "t", 0, q, store.read_handle(d)["window_hash"])
    p_pt = store.write_pred(tmp_path / "o", "t", 1, np.repeat(pt[..., None], 9, -1), store.read_handle(d)["window_hash"])
    assert vt.shape == pv.shape
    assert score.score_task(d, p_cp)["wql"] < score.score_task(d, p_pt)["wql"]
