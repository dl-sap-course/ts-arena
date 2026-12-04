"""Split-conformal "+CP" quantiles for point forecasters.

A point forecast scored with WQL equals its scaled MAE, so point state-of-the-art rows are shown with
quantiles from validation residuals added to the point forecast: per channel and horizon step on
regular tasks, per channel on irregular tasks, in z-units (= residuals standardized by the train std,
calibrated on the validation split).
Groups with fewer than `min_n` residuals fall back to the residuals pooled per channel, then over all.

Each level tau uses the finite-sample split-conformal quantile: the ceil((n + 1) tau)-th smallest
residual for tau >= 0.5 and, symmetrically, the floor((n + 1) tau)-th for tau < 0.5 (clamped to the
sample range), so each one-sided quantile covers at least its level on exchangeable data.

Typical use by a staff row, with every array in z-units:

    off = fit_regular(val_point, val_y)                 # [H, C, Q]
    q = apply_regular(test_point, off)                  # [N, H, C, Q]
or `conformalize(task_dir, val_point, test_point)` which reads the validation targets itself.
"""

from __future__ import annotations

import math

import numpy as np

from . import store
from .api import QUANTILE_LEVELS

LEVELS = np.asarray(QUANTILE_LEVELS, np.float64)
MIN_N = 50


def conformal_quantiles(r: np.ndarray, levels=LEVELS) -> np.ndarray:
    """Finite-sample split-conformal quantiles [Q] of residuals r (non-finite entries dropped)."""
    r = np.sort(np.asarray(r, np.float64)[np.isfinite(r)])
    n = len(r)
    if n == 0:
        return np.zeros(len(levels))
    out = np.empty(len(levels))
    for i, tau in enumerate(levels):
        if tau >= 0.5:
            k = math.ceil((n + 1) * tau)  # 1-based rank
        else:
            k = math.floor((n + 1) * tau)
        out[i] = r[min(max(k, 1), n) - 1]
    return np.sort(out)


def fit_regular(val_point: np.ndarray, val_y: np.ndarray, min_n: int = MIN_N) -> np.ndarray:
    """Offsets [H, C, Q] from validation points and targets [N, H, C] (NaN targets ignored)."""
    r = np.asarray(val_y, np.float64) - np.asarray(val_point, np.float64)
    _, H, C = r.shape
    pooled = conformal_quantiles(r.reshape(-1))
    per_c = [conformal_quantiles(r[:, :, c]) if np.isfinite(r[:, :, c]).sum() >= min_n else pooled
             for c in range(C)]
    off = np.empty((H, C, len(LEVELS)))
    for h in range(H):
        for c in range(C):
            rc = r[:, h, c]
            off[h, c] = conformal_quantiles(rc) if np.isfinite(rc).sum() >= min_n else per_c[c]
    return off


def apply_regular(point: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Quantiles [N, H, C, Q] = point [N, H, C] + offsets [H, C, Q]."""
    return (np.asarray(point, np.float64)[..., None] + offsets[None]).astype(np.float32)


def fit_irregular(val_point: np.ndarray, val_y: np.ndarray, val_c: np.ndarray, n_channels: int,
                  min_n: int = MIN_N) -> np.ndarray:
    """Offsets [C, Q] from flat validation points, targets and channel ids [M]."""
    r = np.asarray(val_y, np.float64) - np.asarray(val_point, np.float64)
    c = np.asarray(val_c, np.int64)
    pooled = conformal_quantiles(r)
    return np.stack([conformal_quantiles(r[c == k]) if np.isfinite(r[c == k]).sum() >= min_n else pooled
                     for k in range(n_channels)])


def apply_irregular(point: np.ndarray, c: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Quantiles [M, Q] = point [M] + offsets[c]."""
    return (np.asarray(point, np.float64)[:, None] + offsets[np.asarray(c, np.int64)]).astype(np.float32)


def val_targets(task_dir) -> dict:
    """Validation targets in z-units, in the order a point model predicts them.

    Regular: {"y": [N, H, C]} from the val windows (values[s+L : s+L+H]); irregular: {"y": [M],
    "c": [M], "q_off": [N+1]}."""
    spec = store.read_spec(task_dir)
    st = store.read_stats(task_dir)
    mean, std = st["mean"].astype(np.float64), st["std"].astype(np.float64)
    va = store.read_split(task_dir, "val")
    if spec.regime == "regular":
        L, H = int(spec.context_length), int(spec.horizon)
        v = (va["values"].astype(np.float64) - mean) / std
        y = np.stack([v[s + L:s + L + H] for s in va["starts"]]) if len(va["starts"]) else np.zeros((0, H, len(mean)))
        return {"y": y}
    c = va["q_c"].astype(np.int64)
    return {"y": (va["target"].astype(np.float64) - mean[c]) / std[c], "c": c, "q_off": va["q_off"]}


def conformalize(task_dir, val_point: np.ndarray, test_point: np.ndarray, min_n: int = MIN_N) -> np.ndarray:
    """+CP test quantiles in the prediction-file layout from a point model's z-unit predictions on
    the validation windows (same order as `val_targets`) and on the test windows."""
    spec = store.read_spec(task_dir)
    vt = val_targets(task_dir)
    if spec.regime == "regular":
        return apply_regular(test_point, fit_regular(val_point, vt["y"], min_n))
    test_c = store.read_split(task_dir, "test_ctx")["q_c"]
    return apply_irregular(test_point, test_c, fit_irregular(val_point, vt["y"], vt["c"], spec.n_channels, min_n))


def coverage(q: np.ndarray, y: np.ndarray, lo: int = 0, hi: int = -1) -> float:
    """Share of finite targets inside [q_lo, q_hi] (default the 10-90% interval)."""
    q = np.asarray(q).reshape(-1, q.shape[-1])
    y = np.asarray(y).reshape(-1)
    ok = np.isfinite(y)
    return float(((y >= q[:, lo]) & (y <= q[:, hi]))[ok].mean())
