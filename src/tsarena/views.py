"""Window access, z-scoring, collation per view, and binning helpers between views.

The loop turns a task split into one of two window sets:

- `RegularWindows`: dense windows of a regular task. `grid(idx)` gives a `GridBatch`; `obs(idx)`
  gives the same windows as observation sets (one triplet per observed (step, channel) entry).
- `IrregularWindows`: ragged observation sets of an irregular task; `obs(idx)` pads to the batch
  maximum.

Values are z-scored with the train-split statistics in `stats.npz`. Times are relative to the
forecast origin: regular context steps are -L..-1 and query steps 0..H-1.

Query order of a regular window seen as an observation set: query j is step j // C, channel j % C,
so a `[B, H*C, Q]` output reshapes to the grid order `[B, H, C, Q]`.

`obs_to_grid` and `grid_to_queries` let a grid model run on an irregular task: bin the context to
a fixed grid, run the grid model, and read each query from the horizon bin it falls in.
"""

from __future__ import annotations

import numpy as np
import torch

from .api import GridBatch, ObsBatch

# ------------------------------------------------------------------ z-scoring


def zscore_dense(values: np.ndarray, stats: dict) -> np.ndarray:
    """values [..., C] raw (NaN kept) -> z-units, float32."""
    mean = np.asarray(stats["mean"], np.float32)
    std = np.asarray(stats["std"], np.float32)
    return ((values - mean) / std).astype(np.float32)


def zscore_triplets(v: np.ndarray, c: np.ndarray, stats: dict) -> np.ndarray:
    """values v [n] of channels c [n] raw -> z-units, float32."""
    mean = np.asarray(stats["mean"], np.float32)
    std = np.asarray(stats["std"], np.float32)
    return ((v - mean[c]) / std[c]).astype(np.float32)


# ------------------------------------------------------------------ regular windows


class RegularWindows:
    """Dense windows. Either a series with window starts (train, val) or stacked test contexts."""

    def __init__(self, L: int, H: int, values=None, starts=None, x=None, y=None):
        self.L, self.H = int(L), int(H)
        self.values, self.starts, self.x, self.y = values, starts, x, y
        if values is not None:
            self.n = len(starts)
            self.C = values.shape[1]
        else:
            self.n = len(x)
            self.C = x.shape[2]
        self.has_target = values is not None or y is not None

    @classmethod
    def from_split(cls, split: dict, L: int, H: int, stats: dict) -> RegularWindows:
        if "values" in split:
            return cls(L, H, values=zscore_dense(split["values"], stats), starts=split["starts"].astype(np.int64))
        y = zscore_dense(split["y"], stats) if "y" in split else None
        return cls(L, H, x=zscore_dense(split["x"], stats), y=y)

    def __len__(self) -> int:
        return self.n

    def sizes(self) -> np.ndarray:
        return np.full(self.n, self.L * self.C, np.int64)

    def arrays(self, idx) -> tuple[np.ndarray, np.ndarray | None]:
        """Context [b, L, C] and target [b, H, C] (or None), z-units with NaN for missing."""
        idx = np.asarray(idx, np.int64)
        if self.values is not None:
            s = self.starts[idx][:, None]
            x = self.values[s + np.arange(self.L)]
            y = self.values[s + self.L + np.arange(self.H)]
            return x, y
        return self.x[idx], (self.y[idx] if self.y is not None else None)

    def grid(self, idx, with_target: bool = True) -> GridBatch:
        x, y = self.arrays(idx)
        return collate_grid(x, y if with_target else None)

    def obs(self, idx, with_target: bool = True) -> ObsBatch:
        x, y = self.arrays(idx)
        return regular_to_obs(x, y if with_target else None, self.H)


def collate_grid(x: np.ndarray, y: np.ndarray | None) -> GridBatch:
    """NaN -> 0 with masks."""
    m = ~np.isnan(x)
    b = GridBatch(x=torch.from_numpy(np.nan_to_num(x, nan=0.0)), mask=torch.from_numpy(m))
    if y is not None:
        tm = ~np.isnan(y)
        b.target = torch.from_numpy(np.nan_to_num(y, nan=0.0))
        b.target_mask = torch.from_numpy(tm)
    return b


def regular_to_obs(x: np.ndarray, y: np.ndarray | None, H: int) -> ObsBatch:
    """Dense windows as observation sets. Context slots are all L*C entries (missing ones masked);
    queries are all H*C entries in (step, channel) order; without targets every query is real."""
    B, L, C = x.shape
    t = np.repeat(np.arange(-L, 0, dtype=np.float32), C)
    c = np.tile(np.arange(C, dtype=np.int64), L)
    qt = np.repeat(np.arange(0, H, dtype=np.float32), C)
    qc = np.tile(np.arange(C, dtype=np.int64), H)
    xv = x.reshape(B, L * C)
    batch = ObsBatch(
        ctx_t=torch.from_numpy(np.broadcast_to(t, (B, L * C)).copy()),
        ctx_c=torch.from_numpy(np.broadcast_to(c, (B, L * C)).copy()),
        ctx_v=torch.from_numpy(np.nan_to_num(xv, nan=0.0)),
        ctx_mask=torch.from_numpy(~np.isnan(xv)),
        q_t=torch.from_numpy(np.broadcast_to(qt, (B, H * C)).copy()),
        q_c=torch.from_numpy(np.broadcast_to(qc, (B, H * C)).copy()),
        q_mask=torch.ones(B, H * C, dtype=torch.bool),
    )
    if y is not None:
        yv = y.reshape(B, H * C)
        batch.target = torch.from_numpy(np.nan_to_num(yv, nan=0.0))
        batch.q_mask = torch.from_numpy(~np.isnan(yv))
    return batch


# ------------------------------------------------------------------ irregular windows


class IrregularWindows:
    """Ragged observation sets (flattened arrays with offsets), z-scored per channel."""

    def __init__(self, split: dict, stats: dict):
        co, qo = split["ctx_off"].astype(np.int64), split["q_off"].astype(np.int64)
        self.n = len(co) - 1
        cv = zscore_triplets(split["ctx_v"], split["ctx_c"], stats)
        tg = zscore_triplets(split["target"], split["q_c"], stats) if "target" in split else None
        self.ctx = [(split["ctx_t"][a:b].astype(np.float32), split["ctx_c"][a:b].astype(np.int64), cv[a:b])
                    for a, b in zip(co[:-1], co[1:])]
        self.q = [(split["q_t"][a:b].astype(np.float32), split["q_c"][a:b].astype(np.int64),
                   None if tg is None else tg[a:b]) for a, b in zip(qo[:-1], qo[1:])]
        self.q_off = qo
        self.has_target = tg is not None

    def __len__(self) -> int:
        return self.n

    def sizes(self) -> np.ndarray:
        return np.array([len(c[0]) for c in self.ctx], np.int64)

    def obs(self, idx, with_target: bool = True) -> ObsBatch:
        idx = list(np.asarray(idx, np.int64))
        B = len(idx)
        N = max(1, max(len(self.ctx[i][0]) for i in idx))
        M = max(1, max(len(self.q[i][0]) for i in idx))
        ct = np.zeros((B, N), np.float32); cc = np.zeros((B, N), np.int64)
        cv = np.zeros((B, N), np.float32); cm = np.zeros((B, N), bool)
        qt = np.zeros((B, M), np.float32); qc = np.zeros((B, M), np.int64)
        qm = np.zeros((B, M), bool); tg = np.zeros((B, M), np.float32)
        for r, i in enumerate(idx):
            t, c, v = self.ctx[i]
            n = len(t)
            ct[r, :n], cc[r, :n], cv[r, :n], cm[r, :n] = t, c, v, True
            t, c, y = self.q[i]
            m = len(t)
            qt[r, :m], qc[r, :m], qm[r, :m] = t, c, True
            if y is not None:
                tg[r, :m] = y
        b = ObsBatch(*(torch.from_numpy(a) for a in (ct, cc, cv, cm, qt, qc, qm)))
        if with_target and self.has_target:
            b.target = torch.from_numpy(tg)
        return b

    def n_queries(self, idx) -> np.ndarray:
        return np.array([len(self.q[i][0]) for i in idx], np.int64)


# ------------------------------------------------------------------ binning between views


def _bin_index(t: torch.Tensor, t_min: float, t_max: float, n_bins: int) -> torch.Tensor:
    width = max(float(t_max) - float(t_min), 1e-12)
    k = torch.floor((t - t_min) / width * n_bins).long()
    return k.clamp_(0, n_bins - 1)


def obs_to_grid(batch: ObsBatch, n_channels: int, n_bins: int, t_min: float, t_max: float):
    """Bin context triplets into a grid: x [B, n_bins, C] (mean value per bin, 0 where empty) and
    mask [B, n_bins, C] (True where at least one observation). Times outside [t_min, t_max] go to
    the edge bins, so no observation is dropped."""
    B, _ = batch.ctx_t.shape
    C = int(n_channels)
    k = _bin_index(batch.ctx_t, t_min, t_max, n_bins)
    flat = k * C + batch.ctx_c.clamp(0, C - 1)
    w = batch.ctx_mask.to(batch.ctx_v.dtype)
    s = torch.zeros(B, n_bins * C, dtype=batch.ctx_v.dtype, device=batch.ctx_v.device)
    n = torch.zeros_like(s)
    s.scatter_add_(1, flat, batch.ctx_v * w)
    n.scatter_add_(1, flat, w)
    x = (s / n.clamp_min(1.0)).view(B, n_bins, C)
    return x, (n > 0).view(B, n_bins, C)


def grid_to_queries(grid: torch.Tensor, batch: ObsBatch, t_min: float, t_max: float) -> torch.Tensor:
    """Read query outputs from a grid output grid [B, n_bins, C, Q]: query (t, c) takes the bin that
    contains t (edge bins outside [t_min, t_max]). Returns [B, M, Q]."""
    B, n_bins, C, Q = grid.shape
    k = _bin_index(batch.q_t, t_min, t_max, n_bins)
    flat = (k * C + batch.q_c.clamp(0, C - 1)).unsqueeze(-1).expand(-1, -1, Q)
    return torch.gather(grid.reshape(B, n_bins * C, Q), 1, flat)


def sort_quantiles(pred: torch.Tensor) -> torch.Tensor:
    """Sort the quantile axis (last) so that predictions do not cross."""
    return torch.sort(pred, dim=-1).values


# ------------------------------------------------------------------ loss and metric


def pinball(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, levels) -> torch.Tensor:
    """2 x mean pinball loss over levels and valid targets (equals WQL in z-units). pred [..., Q]."""
    lv = torch.as_tensor(levels, dtype=pred.dtype, device=pred.device)
    d = target.unsqueeze(-1).to(pred.dtype) - pred
    pl = torch.maximum(lv * d, (lv - 1) * d).mean(-1)
    m = mask.to(pred.dtype)
    return 2 * (pl * m).sum() / m.sum().clamp_min(1.0)


def pinball_sum(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, levels) -> tuple[float, float]:
    """Sum of 2 x level-mean pinball over valid targets, and their count (for exact pooled WQL)."""
    lv = torch.as_tensor(levels, dtype=torch.float32, device=pred.device)
    d = target.unsqueeze(-1).float() - pred.float()
    pl = torch.maximum(lv * d, (lv - 1) * d).mean(-1)
    m = mask.float()
    return float(2 * (pl * m).sum()), float(m.sum())
