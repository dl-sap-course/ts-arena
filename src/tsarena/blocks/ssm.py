"""Mamba (selective state-space) layer in plain PyTorch.

`Mamba(d_model, d_state, d_conv, expand)` takes the same arguments and is called the same way as
`mamba_ssm.Mamba` (Gu and Dao, 2023, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
arXiv:2312.00752): x [B, L, d_model] -> [B, L, d_model]. `mamba_ssm` itself is not allowed in submissions:
its CUDA kernels are not built for the reference GPU (compute capability 5.2), so this version runs the
selective scan as a loop over the sequence. It is exact but slower: keep L to a few hundred tokens
(patches or windows, not raw steps of long series).

Masks follow the blocks' convention (True = real token). Padded tokens are identity steps of the scan
(their input and step size are zeroed), so their values never change the outputs at real tokens, in
either direction. With trailing padding (as `blocks.pad` produces) the outputs at real tokens equal those
of the unpadded sequence. `MambaBlock` adds the pre-norm residual wrapper and an optional backward scan.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def selective_scan(u: torch.Tensor, delta: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor,
                   D: torch.Tensor) -> torch.Tensor:
    """Reference selective scan. u, delta [b, L, d]; A [d, n]; B, C [b, L, n]; D [d] -> y [b, L, d].

    h_t = exp(delta_t A) h_{t-1} + delta_t B_t u_t;  y_t = C_t h_t + D u_t  (computed in float32)."""
    dtype = u.dtype
    u, delta, B, C = u.float(), delta.float(), B.float(), C.float()
    dA = torch.exp(delta.unsqueeze(-1) * A.float())  # [b, L, d, n]
    dBu = delta.unsqueeze(-1) * B.unsqueeze(2) * u.unsqueeze(-1)  # [b, L, d, n]
    h = u.new_zeros(u.shape[0], u.shape[2], A.shape[1])
    ys = []
    for t in range(u.shape[1]):
        h = dA[:, t] * h + dBu[:, t]
        ys.append((h * C[:, t].unsqueeze(1)).sum(-1))
    y = torch.stack(ys, 1) + u * D.float()
    return y.to(dtype)


class Mamba(nn.Module):
    """Mamba-1 layer (same constructor and call as `mamba_ssm.Mamba`). x [B, L, d_model] -> [B, L, d_model].

    `mask` [B, L] bool (True = real token) is optional; pad at the end for batch-independent outputs."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, dt_rank="auto",
                 dt_min: float = 1e-3, dt_max: float = 0.1, dt_init_floor: float = 1e-4, bias: bool = False,
                 conv_bias: bool = True):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=bias)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1,
                                bias=conv_bias)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        # step-size bias: softplus^-1 of a log-uniform draw in [dt_min, dt_max], as in mamba_ssm
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = dt.clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        L = x.shape[1]
        xi, z = self.in_proj(x).chunk(2, -1)
        if mask is not None:
            xi = xi * mask.unsqueeze(-1).to(xi.dtype)
        xi = F.silu(self.conv1d(xi.transpose(1, 2))[..., :L].transpose(1, 2))
        if mask is not None:
            xi = xi * mask.unsqueeze(-1).to(xi.dtype)
        dt, Bm, Cm = self.x_proj(xi).split([self.dt_rank, self.d_state, self.d_state], -1)
        dt = F.softplus(self.dt_proj(dt))
        if mask is not None:  # identity steps at padded tokens: exp(0 A) h + 0
            dt = dt * mask.unsqueeze(-1).to(dt.dtype)
        y = selective_scan(xi, dt, -torch.exp(self.A_log), Bm, Cm, self.D)
        return self.out_proj(y * F.silu(z))


class MambaBlock(nn.Module):
    """Pre-norm residual Mamba block: x + Mamba(LayerNorm(x)) [+ the same scan run backwards].

    x [B, L, d_model], mask [B, L] bool or None -> [B, L, d_model]; padded tokens come back unchanged.
    `bidirectional=True` adds a second Mamba over the reversed sequence (for encoders that may look ahead)."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 bidirectional: bool = False, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fwd = Mamba(d_model, d_state, d_conv, expand)
        self.bwd = Mamba(d_model, d_state, d_conv, expand) if bidirectional else None
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm(x)
        y = self.fwd(h, mask)
        if self.bwd is not None:
            rm = mask.flip(1) if mask is not None else None
            y = y + self.bwd(h.flip(1), rm).flip(1)
        y = self.drop(y)
        if mask is not None:
            y = y * mask.unsqueeze(-1).to(y.dtype)
        return x + y
