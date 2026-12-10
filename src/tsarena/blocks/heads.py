"""Quantile heads and reshaping helpers between the obs and grid output layouts."""

from __future__ import annotations

import math
from statistics import NormalDist

import torch
import torch.nn.functional as F
from torch import nn

from ..api import QUANTILE_LEVELS


def _mlp(d_in: int, d_out: int, hidden: int | None) -> nn.Module:
    if not hidden:
        return nn.Linear(d_in, d_out)
    return nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, d_out))


class QuantileHead(nn.Module):
    """Linear (or one-hidden-layer MLP) map to Q quantiles. x [..., d_in] -> [..., Q].
    Quantiles may cross; sort them (`tsarena.views.sort_quantiles`) or use MonotoneQuantileHead."""

    def __init__(self, d_in: int, n_quantiles: int = len(QUANTILE_LEVELS), hidden: int | None = None):
        super().__init__()
        self.net = _mlp(d_in, n_quantiles, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MonotoneQuantileHead(nn.Module):
    """Non-crossing quantiles: a median plus cumulative softplus increments on each side.

    x [..., d_in] -> [..., Q], ordered as `levels` (ascending). The level closest to 0.5 is the
    median; output[k+1] - output[k] = softplus(...) + min_gap > 0 for every k, so quantiles never cross
    (min_gap, in output units, keeps them apart when softplus underflows).
    The increments are initialized to the gaps of a standard normal at `levels` (z-units), so an
    untrained head already predicts a unit-width distribution around its median.
    """

    def __init__(self, d_in: int, levels=QUANTILE_LEVELS, hidden: int | None = None, min_gap: float = 1e-4):
        super().__init__()
        self.min_gap = float(min_gap)
        levels = [float(x) for x in levels]
        self.Q = len(levels)
        self.mid = min(range(self.Q), key=lambda i: abs(levels[i] - 0.5))
        self.net = _mlp(d_in, self.Q, hidden)
        z = [NormalDist().inv_cdf(p) for p in levels]
        gaps = [z[i + 1] - z[i] for i in range(self.Q - 1)]
        # softplus^{-1}(g) = log(exp(g) - 1), added to the Q - 1 increment outputs
        self.register_buffer("gap_init", torch.tensor([math.log(math.expm1(g)) for g in gaps]), persistent=False)
        last = self.net if isinstance(self.net, nn.Linear) else self.net[-1]
        with torch.no_grad():
            last.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x)
        med = raw[..., self.mid:self.mid + 1]
        inc = torch.cat([raw[..., :self.mid], raw[..., self.mid + 1:]], dim=-1)  # Q - 1 slots
        inc = F.softplus(inc + self.gap_init.to(raw.dtype)) + self.min_gap  # gaps between adjacent levels
        cum = torch.cumsum(inc, dim=-1)  # cum[k] = sum of gaps 0..k
        zero = torch.zeros_like(med)
        offsets = torch.cat([zero, cum], dim=-1)  # offset of level k from level 0
        return med + offsets - offsets[..., self.mid:self.mid + 1]


def obs_to_grid_order(pred: torch.Tensor, H: int, C: int) -> torch.Tensor:
    """[B, H*C, Q] in the loop's regular query order (query j = step j // C, channel j % C)
    -> [B, H, C, Q]."""
    return pred.reshape(pred.shape[0], H, C, *pred.shape[2:])


def grid_to_obs_order(pred: torch.Tensor) -> torch.Tensor:
    """[B, H, C, Q] -> [B, H*C, Q] in the loop's regular query order."""
    return pred.reshape(pred.shape[0], pred.shape[1] * pred.shape[2], *pred.shape[3:])
