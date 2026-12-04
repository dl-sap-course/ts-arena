"""tsarena.blocks.attention: shapes, key masks, empty contexts, bias, gradients."""

import torch

from tsarena.blocks import (
    CrossAttentionBlock,
    MaskedMultiheadAttention,
    TransformerBlock,
)


def _garbage_pad(x, mask):
    return torch.where(mask.unsqueeze(-1), x, torch.randn_like(x) * 100)


def test_mha_shapes_and_mask():
    torch.manual_seed(0)
    att = MaskedMultiheadAttention(16, 4).eval()
    q, kv = torch.randn(2, 5, 16), torch.randn(2, 7, 16)
    m = torch.tensor([[1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    a = att(q, kv, m)
    b = att(q, _garbage_pad(kv, m), m)
    assert a.shape == (2, 5, 16)
    torch.testing.assert_close(a, b)


def test_mha_empty_context_is_zero_and_finite():
    att = MaskedMultiheadAttention(8, 2)
    out = att(torch.randn(2, 3, 8), torch.randn(2, 4, 8), torch.zeros(2, 4, dtype=torch.bool))
    assert torch.isfinite(out).all() and (out == 0).all()


def test_mha_bias_changes_output():
    torch.manual_seed(0)
    att = MaskedMultiheadAttention(8, 2).eval()
    q, kv = torch.randn(1, 3, 8), torch.randn(1, 4, 8)
    bias = torch.zeros(1, 1, 3, 4)
    bias[..., 0] = -1e9  # forbid key 0 through the bias
    m = torch.tensor([[0, 1, 1, 1]], dtype=torch.bool)
    torch.testing.assert_close(att(q, kv, None, bias), att(q, kv, m))


def test_transformer_block_padding_and_grad():
    torch.manual_seed(0)
    blk = TransformerBlock(16, 4, dropout=0.1).eval()
    x = torch.randn(2, 6, 16, requires_grad=True)
    m = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    a = blk(x, m)
    b = blk(_garbage_pad(x.detach(), m), m)
    torch.testing.assert_close(a[m], b[m])
    assert (a[~m] == 0).all()
    a.sum().backward()
    assert x.grad is not None and x.grad[m].abs().sum() > 0
    assert all(p.grad is not None for p in blk.parameters())


def test_cross_attention_block():
    torch.manual_seed(0)
    blk = CrossAttentionBlock(16, 4).eval()
    q, ctx = torch.randn(3, 4, 16), torch.randn(3, 9, 16)
    m = torch.rand(3, 9) > 0.4
    m[0] = False  # one window without context
    a = blk(q, ctx, m)
    torch.testing.assert_close(a, blk(q, _garbage_pad(ctx, m), m))
    assert a.shape == (3, 4, 16) and torch.isfinite(a).all()
