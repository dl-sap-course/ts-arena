"""tsarena.blocks.losses: agreement with the loop's default loss, masks, weights."""

import torch

from tsarena.api import TaskSpec
from tsarena.blocks import (
    crps_from_quantiles,
    mse_on_median,
    pinball,
    weighted_horizon_loss,
)
from tsarena.views import pinball as loop_pinball

SPEC = TaskSpec("irregular", 2, 1.0, 1.0)


def test_crps_equals_loop_default():
    torch.manual_seed(0)
    pred, y, m = torch.randn(3, 7, 9), torch.randn(3, 7), torch.rand(3, 7) > 0.3
    torch.testing.assert_close(crps_from_quantiles(pred, y, m, SPEC), loop_pinball(pred, y, m, SPEC.quantile_levels))
    torch.testing.assert_close(2 * pinball(pred, y, m), crps_from_quantiles(pred, y, m))


def test_masked_entries_ignored():
    pred, y = torch.randn(2, 5, 9), torch.randn(2, 5)
    m = torch.rand(2, 5) > 0.5
    m[0, 0] = True
    y2 = torch.where(m, y, torch.full_like(y, 1e6))
    torch.testing.assert_close(pinball(pred, y, m, SPEC), pinball(pred, y2, m, SPEC))
    torch.testing.assert_close(mse_on_median(pred, y, m, SPEC), mse_on_median(pred, y2, m, SPEC))


def test_mse_on_median():
    pred = torch.zeros(1, 2, 9)
    pred[..., 4] = torch.tensor([1.0, 3.0])
    assert float(mse_on_median(pred, torch.zeros(1, 2), torch.ones(1, 2, dtype=torch.bool))) == 5.0


def test_weighted_horizon_loss():
    torch.manual_seed(0)
    pred = torch.randn(2, 6, 9, requires_grad=True)
    y, m, qt = torch.randn(2, 6), torch.ones(2, 6, dtype=torch.bool), torch.arange(6.0).expand(2, 6)
    torch.testing.assert_close(weighted_horizon_loss(pred, y, m, qt, 6.0), crps_from_quantiles(pred, y, m))
    loss = weighted_horizon_loss(pred, y, m, qt, 6.0, weight_fn=lambda r: 1 + r)
    loss.backward()
    g = pred.grad.abs().sum(-1).mean(0)
    assert torch.isfinite(loss) and g[-1] > 0
    # all weight on the first step = loss of that step only
    only0 = weighted_horizon_loss(pred, y, m, qt, 6.0, weight_fn=lambda r: (r == 0).float() + 1e-12)
    torch.testing.assert_close(only0, crps_from_quantiles(pred[:, :1], y[:, :1], m[:, :1]), atol=1e-5, rtol=1e-4)
