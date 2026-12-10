"""tsarena.blocks.time: shapes, continuous inputs, gradients."""

import torch

from tsarena.blocks import (
    LearnedFourierTime,
    SinusoidalTimeEncoding,
    Time2Vec,
)


def test_shapes():
    t = torch.randn(2, 5)
    assert SinusoidalTimeEncoding(8)(t).shape == (2, 5, 8)
    assert LearnedFourierTime(8, scale=10.0)(t).shape == (2, 5, 8)
    assert Time2Vec(6)(t).shape == (2, 5, 6)


def test_sinusoidal_bounded_and_continuous():
    enc = SinusoidalTimeEncoding(16)
    a, b = enc(torch.tensor([0.3])), enc(torch.tensor([0.3 + 1e-6]))
    assert (a.abs() <= 1).all() and (a - b).abs().max() < 1e-3


def test_learned_time_gradient():
    for enc in (LearnedFourierTime(8), Time2Vec(8)):
        t = torch.rand(4, requires_grad=True)
        enc(t).sum().backward()
        assert t.grad is not None and all(p.grad is not None for p in enc.parameters())
