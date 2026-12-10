"""Public task registry: task id -> builder, and `build` to materialize a task with tsarena.store.

Budgets are one constant per regime (time caps and the epoch cap, see tsarena.loop.fit); tests pass `budgets=`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import store
from ..api import TaskSpec
from . import bridge, ltsf, p3
from .fetch import MANIFEST
from .windows import channel_stats, dense_stats, irregular_splits, max_per_window

REGIME_BUDGETS = {
    "regular": {"train_budget_s": 3600.0, "predict_budget_s": 120.0, "max_epochs": 30},
    "irregular": {"train_budget_s": 3600.0, "predict_budget_s": 120.0, "max_epochs": 200},
}  # caps of a fit (RULES.md § 6), the same as the runner's
TEST_STRIDE = 8                      # base stride of test windows (irregular tasks and short regular horizons)
MAX_PRED_BYTES = 100_000_000         # bound on one prediction file: n_windows x H x C x 9 levels x 4 bytes (96->96 keeps stride 8)
LTSF_LOOKBACKS = (96, 336)           # regular tasks: lookback x horizon grid
LTSF_HORIZONS = (96, 720)
LTSF_DATASETS = {"etth1": ("ETTh1", "ett"), "ettm1": ("ETTm1", "ett"), "weather": ("weather", "weather")}
BRIDGE_L, BRIDGE_H = 96, 24


def ltsf_test_stride(n_rows: int, L: int, H: int, C: int, base: int = TEST_STRIDE,
                     max_bytes: int = MAX_PRED_BYTES) -> int:
    """Smallest multiple of `base` keeping the test prediction file of a regular task under `max_bytes`."""
    stride = base
    while ((n_rows - L - H) // stride + 1) * H * C * 9 * 4 > max_bytes:
        stride += base
    return stride


PUBLIC_TASKS: dict[str, dict] = {
    "p3_physionet2012": {"kind": "p3", "fn": p3.physionet2012, "source": "physionet2012", "regime": "irregular",
                         "name": "p3/physionet2012/36-3", "bridge": False},
    "p3_ushcn": {"kind": "p3", "fn": p3.ushcn, "source": "ushcn", "regime": "irregular",
                 "name": "p3/ushcn/150-3", "bridge": False},
    "p3_activity": {"kind": "p3", "fn": p3.activity, "source": "human_activity", "regime": "irregular",
                    "name": "p3/human_activity/3000-300", "bridge": False},
    **{f"ltsf_{key}_{L}_{H}": {"kind": "ltsf", "dataset": ds, "source": src, "regime": "regular", "L": L, "H": H,
                               "name": f"ltsf/{ds}/{L}-{H}", "bridge": False}
       for key, (ds, src) in LTSF_DATASETS.items() for L in LTSF_LOOKBACKS for H in LTSF_HORIZONS},
    "bridge_etth2": {"kind": "bridge", "dataset": "ETTh2", "source": "ett", "regime": "irregular",
                     "name": f"bridge/ETTh2/{BRIDGE_L}-{BRIDGE_H}", "bridge": True},
}


def _split_hashes(splits: dict) -> dict:
    return {k: store.window_hash(v) for k, v in splits.items()}


def _n_windows(splits: dict, regime_format: str) -> dict:
    if regime_format == "regular":
        return {"train": len(splits["train"]["starts"]), "val": len(splits["val"]["starts"]),
                "test": len(splits["test_ctx"]["x"])}
    return {"train": len(splits["train"]["ctx_off"]) - 1, "val": len(splits["val"]["ctx_off"]) - 1,
            "test": len(splits["test_ctx"]["ctx_off"]) - 1}


def _build_p3(info, raw_dir):
    win, C, train_series, meta = info["fn"](Path(raw_dir) / info["source"])
    splits = irregular_splits(win)
    st = channel_stats(train_series, C)
    w0 = win["test"][0]
    ctx_len = float(w0.t_split - w0.t_start)
    horizon = float(meta["pred_len"]) if meta["time_unit"] == "ms" else float(
        max(float(splits[s]["q_t"].max()) for s in ("train", "val", "test_ctx")))
    return splits, C, st, ctx_len, horizon, meta, None


def _build_ltsf(info, raw_dir):
    name = info["dataset"]
    x, cols = ltsf.ltsf_frame(name, raw_dir)
    L, H = int(info["L"]), int(info["H"])
    seg = ltsf.segments(x, ltsf.LTSF[name][1], L)
    a, b = seg["test"]
    stride = ltsf_test_stride(b - a, L, H, x.shape[1])
    splits = ltsf.regular_splits(x, seg, L, H, stride)
    splits.pop("_test_starts")
    a, b = seg["train"]
    st = dense_stats(x[a:b])
    meta = {"protocol": "LTSF", "time_unit": "steps", "channels": cols, "segments": seg,
            "notes": "Time-Series-Library splits; train/val stride 1; values raw (Weather keeps -9999)"}
    return splits, x.shape[1], st, float(L), float(H), meta, stride


def _build_bridge(info, raw_dir):
    name = info["dataset"]
    x, cols = ltsf.ltsf_frame(name, raw_dir)
    seg = ltsf.segments(x, ltsf.LTSF[name][1], BRIDGE_L)
    win = {}
    for k, s in enumerate(("train", "val", "test")):
        a, b = seg[s]
        win[s] = bridge.bridge_windows(x[a:b], BRIDGE_L, BRIDGE_H, TEST_STRIDE if s == "test" else 1, k)
    splits = irregular_splits(win)
    a, b = seg["train"]
    st = dense_stats(x[a:b])
    meta = {"protocol": "Bridge", "time_unit": "steps (1 h)", "channels": cols, "segments": seg,
            "seed": bridge.BRIDGE_SEED, "samplers": list(bridge.SAMPLERS),
            "notes": "TSL ETT splits; context thinned by random samplers; dense targets"}
    return splits, x.shape[1], st, float(BRIDGE_L), float(BRIDGE_H), meta, TEST_STRIDE


def build(task_id: str, raw_dir, out_root, budgets: dict | None = None) -> Path:
    """Build public task `task_id` from the originals in raw_dir (see fetch.fetch) into out_root/task_id."""
    info = PUBLIC_TASKS[task_id]
    fn = {"p3": _build_p3, "ltsf": _build_ltsf, "bridge": _build_bridge}[info["kind"]]
    splits, C, st, ctx_len, horizon, meta, stride = fn(info, raw_dir)
    regime = info["regime"]
    b = dict(REGIME_BUDGETS[regime], **(budgets or {}))
    if info["kind"] == "ltsf":
        spec = TaskSpec("regular", C, ctx_len, horizon, views=("grid", "obs"),
                        max_obs_per_window=store.pow2_ceil(int(info["L"]) * C),
                        max_queries_per_window=int(info["H"]) * C, **b)
    else:
        spec = TaskSpec("irregular", C, ctx_len, horizon, views=("obs",),
                        max_obs_per_window=store.pow2_ceil(max_per_window(splits, "ctx")),
                        max_queries_per_window=max_per_window(splits, "q", ("train", "val", "test_ctx")), **b)
    src = MANIFEST[info["source"]]
    handle = {
        "name": info["name"], "protocol": meta["protocol"], "regime": regime, "bridge": info["bridge"],
        "test_stride": stride, "licence_ids": [src["licence"]], "sources": [info["source"]],
        "attribution": src["attribution"], "hidden": False, "n_windows": _n_windows(
            splits, "regular" if info["kind"] == "ltsf" else "irregular"),
        "split_hashes": _split_hashes(splits), "stats_from": "train", "meta": _jsonable(meta),
    }
    return store.write_task(out_root, task_id, spec, {"mean": st["mean"], "std": st["std"]}, splits, handle)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o
