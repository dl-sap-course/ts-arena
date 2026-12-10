"""Student-facing types. Shared contract of the kit, the runner and the scorer.

Units: values are z-scored by the staff loop with train-split statistics; models predict in z-units.
Times are relative to the forecast origin: regular tasks use steps (context t = -L..-1, queries
t = 0..H-1); irregular tasks use the protocol's normalized time units.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import torch

QUANTILE_LEVELS: tuple[float, ...] = tuple(float(x) for x in np.round(np.arange(0.1, 1.0, 0.1), 2))
N_QUANTILES = len(QUANTILE_LEVELS)


@dataclass(frozen=True)
class TaskSpec:
    """Everything a submission may know about a task. No name, frequency, series count or split size."""

    regime: str  # "regular" | "irregular"
    n_channels: int
    context_length: float  # steps (regular) or normalized time span (irregular)
    horizon: float  # steps (regular) or normalized time span (irregular)
    quantile_levels: tuple[float, ...] = QUANTILE_LEVELS
    views: tuple[str, ...] = ("obs",)  # regular: ("grid", "obs"); irregular: ("obs",)
    max_obs_per_window: int = 0  # rounded up to a power of two
    max_queries_per_window: int = 0
    train_budget_s: float = 3600.0  # time cap of a fit (a safety stop); same for every task of a regime
    predict_budget_s: float = 120.0
    max_epochs: float | None = None  # training cap in passes over the training windows (real + synthetic windows count); None = time cap only

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["quantile_levels"] = list(self.quantile_levels)
        d["views"] = list(self.views)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TaskSpec":
        d = dict(d)
        d["quantile_levels"] = tuple(d.get("quantile_levels", QUANTILE_LEVELS))
        d["views"] = tuple(d.get("views", ("obs",)))
        return cls(**{k: v for k, v in d.items() if k in {f.name for f in dataclasses.fields(cls)}})


def _to(obj, device):
    return type(obj)(**{f.name: (getattr(obj, f.name).to(device) if torch.is_tensor(getattr(obj, f.name)) else getattr(obj, f.name))
                        for f in dataclasses.fields(obj)})


@dataclass
class ObsBatch:
    """Padded observation-set batch. B windows, N context slots, M query slots."""

    ctx_t: torch.Tensor  # [B, N] float
    ctx_c: torch.Tensor  # [B, N] long (channel index)
    ctx_v: torch.Tensor  # [B, N] float (z-units)
    ctx_mask: torch.Tensor  # [B, N] bool, True = real observation
    q_t: torch.Tensor  # [B, M] float
    q_c: torch.Tensor  # [B, M] long
    q_mask: torch.Tensor  # [B, M] bool, True = real query
    target: torch.Tensor | None = None  # [B, M] float (z-units); None at predict time

    def to(self, device) -> "ObsBatch":
        return _to(self, device)


@dataclass
class GridBatch:
    """Dense batch for regular tasks. NaN-free: missing entries are 0 with mask False."""

    x: torch.Tensor  # [B, L, C] float (z-units)
    mask: torch.Tensor  # [B, L, C] bool, True = observed
    target: torch.Tensor | None = None  # [B, H, C]
    target_mask: torch.Tensor | None = None  # [B, H, C] bool

    def to(self, device) -> "GridBatch":
        return _to(self, device)


# Model output: ObsBatch -> [B, M, Q]; GridBatch -> [B, H, C, Q], Q = len(quantile_levels),
# quantile axis ordered as QUANTILE_LEVELS. A point model repeats its value Q times.
