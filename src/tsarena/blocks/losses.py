"""Losses on quantile outputs. pred [..., Q], target [...] and mask [...] bool (True = scored),
all in z-units. `levels` is a sequence of quantile levels or a TaskSpec (its quantile_levels)."""

from __future__ import annotations

from collections.abc import Callable

import torch


def _levels(levels, pred):
    lv = getattr(levels, "quantile_levels", levels)
    return torch.as_tensor(lv, dtype=pred.dtype, device=pred.device)


def _masked_mean(x, mask, weight=None):
    m = mask.to(x.dtype) if mask is not None else torch.ones_like(x)
    if weight is not None:
        m = m * weight.to(x.dtype)
    return (x * m).sum() / m.sum().clamp_min(1e-12)


def pinball(pred, target, mask=None, levels=None, weight=None) -> torch.Tensor:
    """Mean pinball (quantile) loss over levels and over the masked entries, optionally weighted
    per entry (`weight` [...], same shape as target). Scalar. levels default: QUANTILE_LEVELS."""
    if levels is None:
        from ..api import QUANTILE_LEVELS as levels
    lv = _levels(levels, pred)
    d = target.unsqueeze(-1).to(pred.dtype) - pred
    pl = torch.maximum(lv * d, (lv - 1) * d).mean(-1)
    return _masked_mean(pl, mask, weight)


def crps_from_quantiles(pred, target, mask=None, levels=None, weight=None) -> torch.Tensor:
    """CRPS approximated from Q quantiles: 2 x mean pinball (the leaderboard's WQL in z-units)."""
    return 2 * pinball(pred, target, mask, levels, weight)


def mse_on_median(pred, target, mask=None, levels=None) -> torch.Tensor:
    """MSE of the quantile closest to 0.5 against the target, over the masked entries."""
    if levels is None:
        from ..api import QUANTILE_LEVELS as levels
    lv = [float(x) for x in getattr(levels, "quantile_levels", levels)]
    k = min(range(len(lv)), key=lambda i: abs(lv[i] - 0.5))
    return _masked_mean((pred[..., k] - target.to(pred.dtype)) ** 2, mask)


def weighted_horizon_loss(pred, target, mask, q_t, horizon: float,
                          weight_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
                          levels=None, base: Callable = crps_from_quantiles) -> torch.Tensor:
    """`base` loss with a per-query weight that depends on the query's position in the horizon.

    q_t [...] query times (same shape as target); horizon: task.horizon. weight_fn maps the relative
    horizon r = q_t / horizon (about in [0, 1]) to a positive weight; default uniform (= base loss).
    Weights are normalized to mean 1 over the masked entries, so the loss scale does not change.
    Example: `weight_fn=lambda r: 1.0 + r` puts twice the weight on the far end.
    """
    if weight_fn is None:
        return base(pred, target, mask, levels)
    r = (q_t / max(float(horizon), 1e-12)).clamp_min(0)
    w = weight_fn(r).to(pred.dtype)
    m = mask.to(pred.dtype)
    w = w / ((w * m).sum() / m.sum().clamp_min(1)).clamp_min(1e-12)
    return base(pred, target, mask, levels, w)
