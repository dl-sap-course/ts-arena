"""On-disk task format shared by the kit, the runner and the scorer.

A materialized task is a directory `<root>/<task_id>/`:

    spec.json          TaskSpec (what a submission may see)
    stats.npz          mean [C], std [C] of the train split (raw units); the loop z-scores with them
    train.npz          training data
    val.npz            validation data
    test_ctx.npz       test contexts and queries, no targets (mounted into the predict container)
    test_targets.npz   test targets (never mounted into a student container)
    handle.json        staff metadata: name, protocol, regime, test_stride, window_hash, licence_ids

Regular tasks (L = context steps, H = horizon steps):
    train.npz / val.npz: values [T, C] float32 raw (NaN = missing), starts [N] int64;
                         window i: context values[s:s+L], target values[s+L:s+L+H]
    test_ctx.npz:        x [N, L, C] float32 raw (NaN = missing)
    test_targets.npz:    y [N, H, C] float32 raw (NaN = missing)

Irregular tasks (ragged, flattened with offsets; times relative to the forecast origin):
    every split:         ctx_t, ctx_c, ctx_v, ctx_off [N+1]; q_t, q_c, q_off [N+1]
    train.npz / val.npz: also target [Q_total] (raw units, aligned with q_*)
    test_ctx.npz:        no target
    test_targets.npz:    target [Q_total], q_off [N+1]

Prediction files (written by the predict phase, read by the scorer; numeric arrays only):
    pred/<task_id>/seed<s>.npz: quantiles float32 ([N, H, C, Q] regular grid order, or [Q_total, Q]
    irregular, aligned with test q_*), levels [Q], window_hash (bytes, dtype S64). Values in z-units.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .api import QUANTILE_LEVELS, TaskSpec

SPLITS = ("train", "val", "test_ctx", "test_targets")


def _save(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def load_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def window_hash(test_ctx: dict, test_targets: dict | None = None) -> str:
    """sha256 over the test context arrays (and targets if given), keys sorted. 64 hex chars."""
    h = hashlib.sha256()
    for part in (test_ctx, test_targets or {}):
        for k in sorted(part):
            a = np.ascontiguousarray(part[k])
            h.update(k.encode())
            h.update(str(a.dtype).encode())
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def write_task(root, task_id: str, spec: TaskSpec, stats: dict, splits: dict, handle: dict) -> Path:
    d = Path(root) / task_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "spec.json").write_text(json.dumps(spec.to_dict(), indent=2))
    _save(d / "stats.npz", mean=np.asarray(stats["mean"], np.float32), std=np.asarray(stats["std"], np.float32))
    for name in SPLITS:
        _save(d / f"{name}.npz", **splits[name])
    h = dict(handle)
    h.setdefault("task_id", task_id)
    h["window_hash"] = window_hash(splits["test_ctx"])
    h.setdefault("quantile_levels", list(QUANTILE_LEVELS))
    (d / "handle.json").write_text(json.dumps(h, indent=2))
    return d


def read_spec(task_dir) -> TaskSpec:
    return TaskSpec.from_dict(json.loads((Path(task_dir) / "spec.json").read_text()))


def read_handle(task_dir) -> dict:
    return json.loads((Path(task_dir) / "handle.json").read_text())


def read_split(task_dir, name: str) -> dict:
    return load_npz(Path(task_dir) / f"{name}.npz")


def read_stats(task_dir) -> dict:
    return load_npz(Path(task_dir) / "stats.npz")


def pow2_ceil(n: int) -> int:
    return 1 if n <= 1 else 1 << (int(n) - 1).bit_length()


def write_pred(out_dir, task_id: str, seed: int, quantiles: np.ndarray, whash: str) -> Path:
    p = Path(out_dir) / "pred" / task_id / f"seed{seed}.npz"
    _save(p, quantiles=np.asarray(quantiles, np.float32), levels=np.asarray(QUANTILE_LEVELS, np.float32),
          window_hash=np.array(whash.encode(), dtype="S64"))
    return p


def read_pred(path) -> dict:
    z = load_npz(path)
    z["window_hash"] = bytes(z["window_hash"]).decode()
    return z


# ---------------------------------------------------------------- synthetic tasks (tests, look-alike sets)

def _ragged(windows):
    """windows: list of (ctx_t, ctx_c, ctx_v, q_t, q_c, target) -> flattened dict with offsets."""
    out = {k: [] for k in ("ctx_t", "ctx_c", "ctx_v", "q_t", "q_c", "target")}
    co, qo = [0], [0]
    for ct, cc, cv, qt, qc, tg in windows:
        out["ctx_t"].append(ct); out["ctx_c"].append(cc); out["ctx_v"].append(cv)
        out["q_t"].append(qt); out["q_c"].append(qc); out["target"].append(tg)
        co.append(co[-1] + len(ct)); qo.append(qo[-1] + len(qt))
    d = {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}
    for k in ("ctx_t", "ctx_v", "q_t", "target"):
        d[k] = d[k].astype(np.float32)
    for k in ("ctx_c", "q_c"):
        d[k] = d[k].astype(np.int64)
    d["ctx_off"] = np.asarray(co, np.int64)
    d["q_off"] = np.asarray(qo, np.int64)
    return d


def make_synthetic_task(root, task_id: str, regime: str, n_channels: int = 3, seed: int = 0,
                        L: int = 32, H: int = 8, n_windows: int = 64, missing: float = 0.0,
                        train_budget_s: float = 20.0, predict_budget_s: float = 20.0) -> Path:
    """Small sinusoid task in the on-disk format, for tests and look-alike dev sets."""
    rng = np.random.default_rng(seed)
    C = n_channels
    if regime == "regular":
        T = L + H + n_windows * 3
        t = np.arange(T)[:, None]
        vals = (np.sin(2 * np.pi * t / (8 + 3 * np.arange(C))) + 0.1 * rng.standard_normal((T, C))).astype(np.float32)
        vals += np.arange(C, dtype=np.float32) * 2.0
        if missing > 0:
            vals[rng.random(vals.shape) < missing] = np.nan
        n_tr, n_va = int(T * 0.6), int(T * 0.2)
        tr, va, te = vals[:n_tr], vals[n_tr - L:n_tr + n_va], vals[n_tr + n_va - L:]
        def starts(a):
            return np.arange(0, len(a) - L - H + 1, dtype=np.int64)
        ts = np.arange(0, len(te) - L - H + 1, 1)
        splits = {
            "train": {"values": tr, "starts": starts(tr)},
            "val": {"values": va, "starts": starts(va)},
            "test_ctx": {"x": np.stack([te[s:s + L] for s in ts])},
            "test_targets": {"y": np.stack([te[s + L:s + L + H] for s in ts])},
        }
        mean, std = np.nanmean(tr, 0), np.nanstd(tr, 0) + 1e-8
        spec = TaskSpec("regular", C, float(L), float(H), views=("grid", "obs"),
                        max_obs_per_window=pow2_ceil(L * C), max_queries_per_window=H * C,
                        train_budget_s=train_budget_s, predict_budget_s=predict_budget_s)
    else:
        def window():
            n = rng.integers(5, 40)
            ct = np.sort(rng.uniform(-1.0, 0.0, n)); cc = rng.integers(0, C, n)
            phase = rng.uniform(0, 2 * np.pi)
            f = lambda tt, c: np.sin(4 * tt + phase + c) + c  # noqa: E731
            cv = f(ct, cc) + 0.05 * rng.standard_normal(n)
            m = rng.integers(1, 12)
            qt = np.sort(rng.uniform(0.0, 0.5, m)); qc = rng.integers(0, C, m)
            return ct, cc, cv, qt, qc, f(qt, qc)
        tr = _ragged([window() for _ in range(n_windows)])
        va = _ragged([window() for _ in range(max(8, n_windows // 4))])
        te = _ragged([window() for _ in range(max(8, n_windows // 4))])
        mean = np.array([tr["ctx_v"][tr["ctx_c"] == c].mean() for c in range(C)])
        std = np.array([tr["ctx_v"][tr["ctx_c"] == c].std() + 1e-8 for c in range(C)])
        ctx_keys = ("ctx_t", "ctx_c", "ctx_v", "ctx_off", "q_t", "q_c", "q_off")
        splits = {"train": tr, "val": va,
                  "test_ctx": {k: te[k] for k in ctx_keys},
                  "test_targets": {"target": te["target"], "q_off": te["q_off"]}}
        max_obs = int(np.diff(np.concatenate([tr["ctx_off"]])).max())
        max_q = int(max(np.diff(tr["q_off"]).max(), np.diff(te["q_off"]).max()))
        spec = TaskSpec("irregular", C, 1.0, 0.5, views=("obs",), max_obs_per_window=pow2_ceil(max(max_obs, 40)),
                        max_queries_per_window=max(max_q, 12), train_budget_s=train_budget_s,
                        predict_budget_s=predict_budget_s)
    handle = {"name": task_id, "protocol": f"synthetic-{regime}", "regime": regime,
              "test_stride": 1, "licence_ids": ["synthetic"], "hidden": False}
    return write_task(root, task_id, spec, {"mean": mean, "std": std}, splits, handle)
