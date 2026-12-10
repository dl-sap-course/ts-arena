"""Pure-PyTorch Mamba: shapes, causality, padding, gradients, and the scan against its recurrence."""

from __future__ import annotations

import pytest
import torch

from tsarena.blocks import Mamba, MambaBlock, selective_scan


def test_selective_scan_matches_the_recurrence():
    torch.manual_seed(0)
    b, L, d, n = 2, 5, 3, 4
    u, delta = torch.randn(b, L, d), torch.rand(b, L, d)
    A, B, C, D = -torch.rand(d, n), torch.randn(b, L, n), torch.randn(b, L, n), torch.randn(d)
    y = selective_scan(u, delta, A, B, C, D)
    h = torch.zeros(b, d, n)
    for t in range(L):
        h = torch.exp(delta[:, t, :, None] * A) * h + delta[:, t, :, None] * B[:, t, None, :] * u[:, t, :, None]
        assert torch.allclose(y[:, t], (h * C[:, t, None, :]).sum(-1) + D * u[:, t], atol=1e-5)


def test_mamba_shape_causality_and_gradients():
    torch.manual_seed(0)
    m = Mamba(16, d_state=8, d_conv=4, expand=2)
    x = torch.randn(3, 12, 16, requires_grad=True)
    y = m(x)
    assert y.shape == x.shape
    x2 = x.detach().clone()
    x2[:, 7:] += torch.randn(3, 5, 16)  # change the future only
    assert torch.allclose(m(x2)[:, :7], y[:, :7].detach(), atol=1e-5)
    y.sum().backward()
    assert x.grad is not None and all(p.grad is not None for p in m.parameters())


@pytest.mark.parametrize("bidirectional", [False, True])
def test_trailing_padding_and_padded_values_do_not_matter(bidirectional):
    torch.manual_seed(0)
    blk = MambaBlock(8, d_state=4, bidirectional=bidirectional).eval()
    real = torch.randn(1, 6, 8)
    alone = blk(real, torch.ones(1, 6, dtype=torch.bool))
    padded = torch.cat([real, torch.randn(1, 4, 8) * 50], 1)
    mask = torch.tensor([[True] * 6 + [False] * 4])
    out = blk(padded, mask)
    assert torch.allclose(out[:, :6], alone, atol=1e-5)
    assert torch.equal(out[:, 6:], padded[:, 6:])  # padded tokens come back unchanged
    other = padded.clone()
    other[:, 6:] = torch.randn(1, 4, 8)
    assert torch.allclose(blk(other, mask)[:, :6], out[:, :6], atol=1e-6)


def test_same_constructor_as_mamba_ssm():
    m = Mamba(d_model=32, d_state=16, d_conv=4, expand=2)
    assert m.d_inner == 64 and m.dt_rank == 2
    assert m.in_proj.out_features == 128 and m.x_proj.out_features == 2 + 32
