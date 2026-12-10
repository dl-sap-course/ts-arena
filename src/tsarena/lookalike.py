"""Synthetic look-alike dev sets for hidden tasks, generated from a published schema only.

A schema (``schemas/<hidden_id>.yaml``) gives bands, not values: regime, kind, a channel-count
range, context and horizon, a missing-rate band, an observations-per-window band (irregular) and
order-of-magnitude window counts. ``make_lookalike`` draws a task inside those bands and writes it in
the on-disk format of ``tsarena.store``, so a submission can be smoke-tested and tuned on a task of
the same shape. No hidden-data statistic enters the generator: each channel is a sum of 1-3 random
sinusoids plus AR(1) noise with a random level and scale, and missingness is MCAR (plus outage
blocks for bridge tasks). The same (schema, seed) always gives the same files.

Kinds:
- ``grid``   regular task: dense [T, C] series, stride-1 train/val windows, test windows every
             ``test_stride`` steps, NaN = missing (context and targets).
- ``rows``   irregular task in the P3 style: per window, observation rows at random times; the
             context is the rows before the origin, the targets are the observed entries of the
             next ``target_rows`` rows.
- ``bridge`` irregular context on a regular grid (steps -L..-1, entries missing), dense targets on
             every channel at steps 0..H-1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .api import QUANTILE_LEVELS, TaskSpec
from .store import _ragged, pow2_ceil, write_task

KINDS = ("grid", "rows", "bridge")


# ---------------------------------------------------------------- helpers


def _band_draw(rng, band, integer=False, log=False):
    lo, hi = float(band[0]), float(band[1])
    if hi < lo:
        lo, hi = hi, lo
    if log and lo > 0:
        x = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    else:
        x = float(rng.uniform(lo, hi))
    return int(round(x)) if integer else x


def _target_windows(schema, split, max_windows, floor=16):
    """Window count for a split: the lower edge of the published band, clipped to [floor, max]."""
    band = (schema.get("n_windows_range") or {}).get(split, [floor, floor])
    return int(np.clip(int(band[0]), floor, max_windows))


class _Signal:
    """Per-channel random signal: level + scale * (sinusoids + AR(1) noise), on any time grid."""

    def __init__(self, rng, n_channels, period_lo, period_hi):
        C = n_channels
        self.rng = rng
        self.level = rng.normal(0.0, 5.0, C)
        self.scale = np.exp(rng.normal(0.0, 1.0, C))
        self.k = rng.integers(1, 4, C)
        self.period = np.exp(rng.uniform(np.log(period_lo), np.log(period_hi), (C, 3)))
        self.amp = rng.uniform(0.3, 1.0, (C, 3))
        self.phase = rng.uniform(0, 2 * np.pi, (C, 3))
        self.phi = rng.uniform(0.5, 0.98, C)
        self.noise = rng.uniform(0.05, 0.4, C)

    def periodic(self, t, c):
        """Deterministic part at times t [N] for channels c [N] (unscaled)."""
        out = np.zeros(len(t))
        for j in range(3):
            on = j < self.k[c]
            out += on * self.amp[c, j] * np.sin(2 * np.pi * t / self.period[c, j] + self.phase[c, j])
        return out

    def dense(self, T):
        """[T, C] series on steps 0..T-1."""
        C = len(self.level)
        t = np.arange(T, dtype=np.float64)
        x = np.empty((T, C))
        for c in range(C):
            base = self.periodic(t, np.full(T, c))
            e = self.rng.standard_normal(T) * self.noise[c]
            ar = np.empty(T)
            ar[0] = e[0]
            for i in range(1, T):
                ar[i] = self.phi[c] * ar[i - 1] + e[i]
            x[:, c] = self.level[c] + self.scale[c] * (base + ar)
        return x.astype(np.float32)

    def at(self, t, c, offset):
        """Values at continuous times; `offset` [C] is a per-window level shift (unscaled)."""
        v = self.periodic(t, c) + offset[c] + self.noise[c] * self.rng.standard_normal(len(t))
        return (self.level[c] + self.scale[c] * v).astype(np.float32)


def _irregular_stats(tr, C):
    mean = np.zeros(C, np.float32)
    std = np.ones(C, np.float32)
    for c in range(C):
        v = tr["ctx_v"][tr["ctx_c"] == c]
        if len(v) > 1:
            mean[c] = v.mean()
            std[c] = v.std() if v.std() > 0 else 1.0
    return {"mean": mean, "std": std}


def _irregular_splits(tr, va, te):
    ctx_keys = ("ctx_t", "ctx_c", "ctx_v", "ctx_off", "q_t", "q_c", "q_off")
    return {"train": tr, "val": va, "test_ctx": {k: te[k] for k in ctx_keys},
            "test_targets": {"target": te["target"], "q_off": te["q_off"]}}


# ---------------------------------------------------------------- generators per kind


def _grid(schema, rng, C, max_windows):
    L, H = int(schema["context_length"]), int(schema["horizon"])
    stride = int(schema.get("test_stride", 8))
    n_tr = _target_windows(schema, "train", max_windows)
    n_va = _target_windows(schema, "val", max(16, max_windows // 4))
    n_te = _target_windows(schema, "test", max(16, max_windows // 4))
    T_tr, T_va, T_te = n_tr + L + H - 1, n_va + H - 1, n_te * stride + H - 1
    T = T_tr + T_va + T_te
    sig = _Signal(rng, C, 4.0, max(8.0, 4.0 * L))
    x = sig.dense(T)
    miss = _band_draw(rng, schema.get("missing_rate_range", [0.0, 0.0]))
    if miss > 0:
        x[rng.random(x.shape) < miss] = np.nan
    tr = x[:T_tr]
    va = x[T_tr - L:T_tr + T_va]
    te = x[T_tr + T_va - L:]

    def starts(a):
        return np.arange(0, len(a) - L - H + 1, dtype=np.int64)

    ts = np.arange(0, len(te) - L - H + 1, stride)
    splits = {"train": {"values": tr, "starts": starts(tr)},
              "val": {"values": va, "starts": starts(va)},
              "test_ctx": {"x": np.stack([te[s:s + L] for s in ts])},
              "test_targets": {"y": np.stack([te[s + L:s + L + H] for s in ts])}}
    with np.errstate(all="ignore"):
        mean = np.nan_to_num(np.nanmean(tr, 0))
        std = np.nan_to_num(np.nanstd(tr, 0), nan=1.0)
    std = np.where(std > 0, std, 1.0)
    spec = TaskSpec("regular", C, float(L), float(H), views=tuple(schema.get("views", ("grid", "obs"))),
                    max_obs_per_window=pow2_ceil(L * C), max_queries_per_window=H * C,
                    train_budget_s=float(schema.get("train_budget_s", 3600.0)),
                    predict_budget_s=float(schema.get("predict_budget_s", 120.0)),
                    max_epochs=schema.get("max_epochs"))
    return spec, {"mean": mean, "std": std}, splits, stride


def _rows(schema, rng, C, max_windows):
    Lc, Hz = float(schema["context_length"]), float(schema["horizon"])
    n_rows_tgt = int(schema.get("target_rows", 3))
    max_obs = int(schema.get("max_obs_per_window", 512))
    max_q = int(schema.get("max_queries_per_window", n_rows_tgt * C))
    obs_band = schema.get("obs_per_window_range", [16, max_obs])
    miss_band = schema.get("missing_rate_range", [0.5, 0.9])
    sig = _Signal(rng, C, Lc / 8, Lc * 4)

    def window():
        miss = min(_band_draw(rng, miss_band), 0.99)
        target_obs = _band_draw(rng, obs_band, integer=True, log=True)
        n_rows = int(np.clip(round(target_obs / max(C * (1 - miss), 1e-3)), 2, max_obs))
        offset = rng.normal(0, 0.5, C)
        rt = np.sort(rng.uniform(-Lc, 0.0, n_rows))
        obs = rng.random((n_rows, C)) >= miss
        obs[np.arange(n_rows), rng.integers(0, C, n_rows)] = True  # each row observes something
        ri, ci = np.nonzero(obs)
        ct, cc = rt[ri], ci
        if len(ct) > max_obs:  # keep the latest observations
            ct, cc = ct[-max_obs:], cc[-max_obs:]
        cv = sig.at(ct, cc, offset)
        qr = np.sort(rng.uniform(0.0, Hz, n_rows_tgt))
        qo = rng.random((n_rows_tgt, C)) >= miss
        qo[np.arange(n_rows_tgt), rng.integers(0, C, n_rows_tgt)] = True
        qi, qc = np.nonzero(qo)
        qt = qr[qi][:max_q]
        qc = qc[:max_q]
        return ct, cc, cv, qt, qc, sig.at(qt, qc, offset)

    n = {s: _target_windows(schema, s, max_windows if s == "train" else max(16, max_windows // 4))
         for s in ("train", "val", "test")}
    tr, va, te = (_ragged([window() for _ in range(n[s])]) for s in ("train", "val", "test"))
    spec = TaskSpec("irregular", C, Lc, Hz, views=tuple(schema.get("views", ("obs",))),
                    max_obs_per_window=max_obs, max_queries_per_window=max_q,
                    train_budget_s=float(schema.get("train_budget_s", 3600.0)),
                    predict_budget_s=float(schema.get("predict_budget_s", 120.0)),
                    max_epochs=schema.get("max_epochs"))
    return spec, _irregular_stats(tr, C), _irregular_splits(tr, va, te), 1


def _bridge(schema, rng, C, max_windows):
    L, H = int(schema["context_length"]), int(schema["horizon"])
    miss_band = schema.get("missing_rate_range", [0.25, 0.75])
    n = {s: _target_windows(schema, s, max_windows if s == "train" else max(16, max_windows // 4))
         for s in ("train", "val", "test")}
    T = sum(n.values()) * 2 + L + H
    sig = _Signal(rng, C, 4.0, max(8.0, 4.0 * L))
    x = sig.dense(T)
    tq = np.repeat(np.arange(H, dtype=np.float64), C)
    cq = np.tile(np.arange(C), H)

    def window():
        s = int(rng.integers(0, T - L - H + 1))
        miss = min(_band_draw(rng, miss_band), 0.98)
        mask = rng.random((L, C)) >= miss
        if rng.random() < 0.3:  # one outage block on a random channel
            c, a = int(rng.integers(0, C)), int(rng.integers(0, L))
            mask[a:a + int(rng.integers(1, max(2, L // 3))), c] = False
        mask[-1, rng.integers(0, C)] = True
        ti, ci = np.nonzero(mask)
        ctx = x[s:s + L]
        return (ti - L).astype(np.float64), ci, ctx[ti, ci], tq, cq, x[s + L:s + L + H].ravel()

    tr, va, te = (_ragged([window() for _ in range(n[s])]) for s in ("train", "val", "test"))
    spec = TaskSpec("irregular", C, float(L), float(H), views=tuple(schema.get("views", ("obs",))),
                    max_obs_per_window=pow2_ceil(L * C), max_queries_per_window=H * C,
                    train_budget_s=float(schema.get("train_budget_s", 3600.0)),
                    predict_budget_s=float(schema.get("predict_budget_s", 120.0)),
                    max_epochs=schema.get("max_epochs"))
    return spec, _irregular_stats(tr, C), _irregular_splits(tr, va, te), 1


# ---------------------------------------------------------------- entry point


def load_schema(path) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text())


def make_lookalike(schema: dict, out_root, task_id: str, seed: int = 0, max_windows: int = 2000) -> Path:
    """Write a synthetic task matching `schema` to `<out_root>/<task_id>/`; returns that directory.

    `max_windows` caps the train window count (val and test get a quarter), so dev sets stay small
    on a laptop; the published band's lower edge is used when it is smaller.
    """
    if isinstance(schema, (str, Path)):
        schema = load_schema(schema)
    kind = schema.get("kind") or ("grid" if schema["regime"] == "regular" else "rows")
    if kind not in KINDS:
        raise ValueError(f"unknown schema kind {kind!r}")
    rng = np.random.default_rng([int(seed), 0x7A11])
    C = _band_draw(rng, schema["n_channels_range"], integer=True)
    C = max(1, C)
    spec, stats, splits, stride = {"grid": _grid, "rows": _rows, "bridge": _bridge}[kind](
        schema, rng, C, max_windows)
    if tuple(spec.quantile_levels) != QUANTILE_LEVELS:
        raise AssertionError("quantile levels must be the contract's")
    handle = {"name": task_id, "protocol": f"lookalike-{kind}", "regime": spec.regime,
              "bridge": kind == "bridge", "test_stride": stride, "licence_ids": ["synthetic"],
              "hidden": False, "lookalike_of": schema.get("id"), "seed": int(seed)}
    return write_task(out_root, task_id, spec, stats, splits, handle)
