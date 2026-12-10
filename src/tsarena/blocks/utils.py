"""Small helpers: parameter count, query gathering, padding masks."""

from __future__ import annotations

import torch
from torch import nn


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    """Number of distinct parameters (shared tensors once). The leaderboard counts all of them."""
    seen, n = set(), 0
    for p in model.parameters():
        if id(p) in seen or (trainable_only and not p.requires_grad):
            continue
        seen.add(id(p))
        n += p.numel()
    return n


def gather_queries(out: torch.Tensor, t_idx: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Read decoder outputs at (time index, channel) queries.

    out [B, T, C, ...] (e.g. a grid of quantiles [B, H, C, Q]); t_idx [B, M] long (step index into T,
    clamped); c [B, M] long (clamped) -> [B, M, ...]. For continuous query times, compute t_idx with
    `time_to_index` or use `tsarena.views.grid_to_queries`.
    """
    B, T, C = out.shape[:3]
    rest = out.shape[3:]
    flat = out.reshape(B, T * C, -1)
    idx = (t_idx.clamp(0, T - 1) * C + c.clamp(0, C - 1)).unsqueeze(-1).expand(-1, -1, flat.shape[-1])
    return torch.gather(flat, 1, idx).reshape(B, t_idx.shape[1], *rest)


def time_to_index(t: torch.Tensor, t0: float, step: float, n: int) -> torch.Tensor:
    """Continuous times t -> long bin index floor((t - t0) / step), clamped to [0, n)."""
    return torch.floor((t - t0) / step).long().clamp(0, n - 1)


def make_padding_mask(lengths, max_len: int | None = None) -> torch.Tensor:
    """lengths [B] (tensor or list) -> mask [B, max_len] bool, True = real (position < length)."""
    lengths = torch.as_tensor(lengths)
    n = int(lengths.max()) if max_len is None else int(max_len)
    return torch.arange(n, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)
