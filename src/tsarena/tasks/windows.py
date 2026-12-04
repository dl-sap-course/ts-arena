"""Windows, train statistics and the ragged on-disk packing of irregular splits.

`Window` and `channel_stats` are our own code. `pack` turns a list of
windows into the flattened arrays of tsarena.store (times relative to the forecast origin).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .obsset import Series


@dataclass
class Window:
    ctx: Series  # observations the model may see
    tq: np.ndarray  # float64 [M] target query times (absolute, protocol units)
    cq: np.ndarray  # int [M] target query channels
    y: np.ndarray  # float32 [M] true values
    t_start: float = 0.0  # window origin
    t_split: float = 0.0  # forecast origin: ctx.t < t_split <= tq


def channel_stats(series: list[Series], n_channels: int) -> dict:
    """Per-channel mean and std of the given (train) series:
    near-constant channels (std <= 1e-6 x the median channel std, or >= 99.9% of observations
    sharing one value) get std 1.0; channels never observed get mean 0, std 1."""
    t = np.concatenate([s.c for s in series]).astype(np.int64)
    v = np.concatenate([s.v for s in series]).astype(np.float64)
    cnt = np.bincount(t, minlength=n_channels)
    mean = np.bincount(t, v, n_channels) / np.maximum(cnt, 1)
    var = np.bincount(t, (v - mean[t]) ** 2, n_channels) / np.maximum(cnt, 1)  # two-pass
    std = np.sqrt(var)
    o = np.lexsort((v, t))
    ts, vs = t[o], v[o]
    first = np.r_[True, (ts[1:] != ts[:-1]) | (vs[1:] != vs[:-1])] if len(ts) else np.zeros(0, bool)
    runs = np.bincount(np.cumsum(first) - 1) if len(ts) else np.zeros(0, int)
    mode = np.zeros(n_channels)
    np.maximum.at(mode, ts[first], runs)
    share = mode / np.maximum(cnt, 1)
    pos = std[(cnt > 0) & (std > 1e-8)]
    med = float(np.median(pos)) if len(pos) else 1.0
    near_constant = (std <= max(1e-8, 1e-6 * med)) | (share >= 0.999)
    return {"count": cnt, "mean": mean, "std": np.where(near_constant, 1.0, std),
            "near_constant": near_constant}


def dense_stats(x: np.ndarray) -> dict:
    """Train mean and population std per column of a dense [T, C] array (TSL StandardScaler);
    zero std becomes 1. NaN entries are ignored."""
    x = np.asarray(x, np.float64)
    mean, std = np.nanmean(x, 0), np.nanstd(x, 0)
    return {"mean": mean, "std": np.where(std > 0, std, 1.0)}


def pack(windows: list[Window], with_target: bool = True) -> dict:
    """Flatten windows into the ragged irregular layout of tsarena.store. Times become
    t - t_split (context < 0 <= queries), in float32."""
    ct, cc, cv, qt, qc, tg = [], [], [], [], [], []
    co, qo = [0], [0]
    for w in windows:
        ct.append(w.ctx.t - w.t_split); cc.append(w.ctx.c); cv.append(w.ctx.v)
        qt.append(np.asarray(w.tq, np.float64) - w.t_split); qc.append(w.cq); tg.append(w.y)
        co.append(co[-1] + len(w.ctx)); qo.append(qo[-1] + len(w.tq))
    cat = lambda xs, dt: (np.concatenate(xs) if xs else np.zeros(0)).astype(dt)
    d = {"ctx_t": cat(ct, np.float32), "ctx_c": cat(cc, np.int64), "ctx_v": cat(cv, np.float32),
         "ctx_off": np.asarray(co, np.int64), "q_t": cat(qt, np.float32), "q_c": cat(qc, np.int64),
         "q_off": np.asarray(qo, np.int64)}
    if with_target:
        d["target"] = cat(tg, np.float32)
    return d


def irregular_splits(win: dict[str, list[Window]]) -> dict:
    """{train, val, test} window lists -> the four store splits."""
    tr, va, te = pack(win["train"]), pack(win["val"]), pack(win["test"])
    ctx = {k: v for k, v in te.items() if k != "target"}
    return {"train": tr, "val": va, "test_ctx": ctx,
            "test_targets": {"target": te["target"], "q_off": te["q_off"]}}


def max_per_window(splits: dict, key: str, names=("train", "val")) -> int:
    off = f"{key}_off"
    return int(max((np.diff(splits[n][off]).max() if len(splits[n][off]) > 1 else 0) for n in names))
