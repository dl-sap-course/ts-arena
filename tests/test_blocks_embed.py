"""tsarena.blocks.embed: tokenizers, grid patches, pad/unpad."""

import torch

from tsarena.blocks import (
    ChannelEmbedding,
    GridPatchEmbedding,
    ObsTokenizer,
    pad,
    unpad,
)


def test_channel_embedding_clamps():
    e = ChannelEmbedding(3, 4)
    assert e(torch.tensor([[0, 2, 7]])).shape == (1, 3, 4)


def test_obs_tokenizer_mask_and_grad():
    tok = ObsTokenizer(3, 16, time_scale=10.0)
    t, c, v = -torch.rand(2, 5) * 10, torch.randint(0, 3, (2, 5)), torch.randn(2, 5, requires_grad=True)
    m = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    x = tok(t, c, v, m)
    assert x.shape == (2, 5, 16) and (x[~m] == 0).all()
    assert tok.query(t, c).shape == (2, 5, 16)
    x.sum().backward()
    assert v.grad[m].abs().sum() > 0 and (v.grad[~m] == 0).all()


def test_grid_patch_embedding_shapes_and_mask():
    pe = GridPatchEmbedding(4, 2, 8)
    x, m = torch.randn(2, 11, 3), torch.rand(2, 11, 3) > 0.3
    tok, pm, pt = pe(x, m)
    P = pe.n_patches(11)
    assert P == 5 and tok.shape == (2, 3, P, 8) and pm.shape == (2, 3, P) and pt.shape == (P,)
    assert float(pt[0]) == -11 + 1.5
    tok2, _, _ = pe(torch.where(m, x, torch.randn_like(x) * 100), m)  # missing values never leak
    torch.testing.assert_close(tok, tok2)
    m0 = torch.zeros_like(m)
    assert not pe(x, m0)[1].any()


def test_pad_unpad_roundtrip():
    seqs = [torch.randn(3, 2), torch.randn(5, 2), torch.randn(1, 2)]
    x, m = pad(seqs)
    assert x.shape == (3, 5, 2) and m.sum().item() == 9
    for a, b in zip(unpad(x, m), seqs):
        torch.testing.assert_close(a, b)
