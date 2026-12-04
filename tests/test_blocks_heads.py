"""tsarena.blocks.heads: shapes, monotone head never crosses, initial spread, reshaping."""

import torch

from tsarena.api import QUANTILE_LEVELS
from tsarena.blocks import (
    MonotoneQuantileHead,
    QuantileHead,
    grid_to_obs_order,
    obs_to_grid_order,
)


def test_quantile_head_shape():
    assert QuantileHead(16)(torch.randn(2, 5, 16)).shape == (2, 5, 9)
    assert QuantileHead(16, hidden=8)(torch.randn(3, 16)).shape == (3, 9)


def test_monotone_never_crosses():
    torch.manual_seed(0)
    head = MonotoneQuantileHead(16, hidden=16)
    for p in head.parameters():
        torch.nn.init.normal_(p, std=3.0)
    out = head(torch.randn(64, 20, 16) * 10)
    assert out.shape == (64, 20, 9)
    assert (out[..., 1:] - out[..., :-1] >= 0).all()  # never crosses, even with huge logits
    small = head(torch.randn(64, 20, 16) * 0.01)
    assert (small[..., 1:] - small[..., :-1] > 0).all()


def test_monotone_init_is_unit_normal_around_median():
    head = MonotoneQuantileHead(4)
    with torch.no_grad():
        head.net.weight.zero_()
    out = head(torch.randn(1, 4))[0].detach()
    assert abs(float(out[4])) < 1e-6
    assert abs(float(out[-1]) - 1.2816) < 2e-3 and abs(float(out[0]) + 1.2816) < 2e-3


def test_monotone_other_levels_and_grad():
    head = MonotoneQuantileHead(8, levels=(0.05, 0.5, 0.95))
    x = torch.randn(5, 8, requires_grad=True)
    y = head(x)
    assert y.shape == (5, 3) and (y[:, 1:] > y[:, :-1]).all()
    y.sum().backward()
    assert x.grad is not None


def test_reshape_roundtrip():
    B, H, C = 2, 4, 3
    g = torch.randn(B, H, C, len(QUANTILE_LEVELS))
    o = grid_to_obs_order(g)
    assert o.shape == (B, H * C, 9)
    torch.testing.assert_close(o[:, 1 * C + 2], g[:, 1, 2])  # query j = step j // C, channel j % C
    torch.testing.assert_close(obs_to_grid_order(o, H, C), g)
