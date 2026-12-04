"""tsarena.blocks.norm: RevIN invertibility (grid and obs), masked statistics, MaskedLayerNorm."""

import torch

from tsarena.blocks import MaskedLayerNorm, RevIN


def test_revin_grid_invertible_and_masked():
    torch.manual_seed(0)
    rv = RevIN(3)
    with torch.no_grad():
        rv.weight.mul_(1.7)
        rv.bias.add_(0.3)
    x = torch.randn(2, 10, 3) * 4 + 2
    m = torch.rand(2, 10, 3) > 0.3
    z, st = rv.normalize(x, m)
    back = rv.denormalize(z, st)
    torch.testing.assert_close(back[m], x[m], atol=1e-4, rtol=1e-4)
    z2, _ = rv.normalize(torch.where(m, x, torch.randn_like(x) * 100), m)
    torch.testing.assert_close(z, z2)
    yq = z.unsqueeze(-1).expand(-1, -1, -1, 9)
    assert rv.denormalize(yq, st).shape == (2, 10, 3, 9)


def test_revin_obs_matches_channel_stats():
    torch.manual_seed(0)
    rv = RevIN(2, affine=False)
    v = torch.tensor([[1.0, 3.0, 10.0, 0.0, 99.0]])
    c = torch.tensor([[0, 0, 1, 1, 1]])
    m = torch.tensor([[True, True, True, False, False]])
    z, (mean, std) = rv.normalize_obs(v, c, m)
    torch.testing.assert_close(mean, torch.tensor([[2.0, 10.0]]))
    assert abs(float(std[0, 0]) - 1.0) < 1e-3 and float(std[0, 1]) == 1.0  # 1 obs -> std 1
    assert (z[~m] == 0).all()
    back = rv.denormalize_obs(z, c, (mean, std))
    torch.testing.assert_close(back[m], v[m], atol=1e-4, rtol=1e-4)
    q = torch.randn(1, 4, 9)
    assert rv.denormalize_obs(q, torch.tensor([[0, 1, 1, 0]]), (mean, std)).shape == (1, 4, 9)


def test_revin_obs_affine_invertible_and_grad():
    rv = RevIN(3)
    with torch.no_grad():
        rv.weight.copy_(torch.tensor([0.5, 2.0, -1.0]))
    v = torch.randn(4, 20, requires_grad=True)
    c, m = torch.randint(0, 3, (4, 20)), torch.rand(4, 20) > 0.2
    z, st = rv.normalize_obs(v, c, m)
    torch.testing.assert_close(rv.denormalize_obs(z, c, st)[m], v[m], atol=1e-4, rtol=1e-4)
    z.sum().backward()
    assert v.grad is not None


def test_masked_layer_norm():
    ln = MaskedLayerNorm(8)
    x = torch.randn(2, 5, 8)
    m = torch.rand(2, 5) > 0.5
    y = ln(x, m)
    assert (y[~m] == 0).all()
    torch.testing.assert_close(y[m], ln.norm(x)[m])
