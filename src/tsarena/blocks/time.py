"""Encodings of continuous time. Inputs `t` are float tensors of any shape `[...]` in the task's time
units (divide by a scale first, or pass `scale`, so that the context span is about 1)."""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalTimeEncoding(nn.Module):
    """Fixed sinusoids of a continuous time (Transformer positional encoding with real-valued t).

    t [...] -> [..., dim]; dim must be even. Periods are geometric from `min_period` to `max_period`
    (in units of t / scale). No parameters.
    """

    def __init__(self, dim: int, min_period: float = 1e-2, max_period: float = 1e2, scale: float = 1.0):
        super().__init__()
        if dim % 2:
            raise ValueError("dim must be even")
        n = dim // 2
        periods = torch.logspace(math.log10(min_period), math.log10(max_period), n)
        self.register_buffer("freq", 2 * math.pi / periods, persistent=False)
        self.scale = float(scale)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        a = (t / self.scale).unsqueeze(-1) * self.freq.to(t.dtype)
        return torch.cat([a.sin(), a.cos()], dim=-1)


class LearnedFourierTime(nn.Module):
    """Sinusoids of a continuous time with learned frequencies and phases.

    t [...] -> [..., dim]; dim must be even. Frequencies start geometric over [1, max_freq] (per unit
    of t / scale) and are trained.
    """

    def __init__(self, dim: int, max_freq: float = 64.0, scale: float = 1.0):
        super().__init__()
        if dim % 2:
            raise ValueError("dim must be even")
        n = dim // 2
        self.freq = nn.Parameter(torch.logspace(0.0, math.log10(max_freq), n))
        self.phase = nn.Parameter(torch.zeros(n))
        self.scale = float(scale)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        a = (t / self.scale).unsqueeze(-1) * self.freq + self.phase
        return torch.cat([a.sin(), a.cos()], dim=-1)


class Time2Vec(nn.Module):
    """Time2Vec: one linear feature and dim - 1 periodic features sin(w t + b), all learned.

    t [...] -> [..., dim].
    """

    def __init__(self, dim: int, scale: float = 1.0):
        super().__init__()
        self.lin = nn.Linear(1, 1)
        self.per = nn.Linear(1, dim - 1)
        self.scale = float(scale)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        x = (t / self.scale).unsqueeze(-1)
        return torch.cat([self.lin(x), torch.sin(self.per(x))], dim=-1)
