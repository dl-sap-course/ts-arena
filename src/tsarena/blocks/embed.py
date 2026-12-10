"""Tokenizers: observation triplets and grid patches, and padding helpers. Masks: bool, True = real entry."""

from __future__ import annotations

import math

import torch
from torch import nn

from .time import LearnedFourierTime


class ChannelEmbedding(nn.Module):
    """Learned vector per channel. c [...] long -> [..., dim]. Indices are clamped to [0, n_channels)
    so padded slots (index 0 or garbage) never raise."""

    def __init__(self, n_channels: int, dim: int):
        super().__init__()
        self.n = int(n_channels)
        self.emb = nn.Embedding(self.n, dim)

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        return self.emb(c.clamp(0, self.n - 1))


class ObsTokenizer(nn.Module):
    """Observation triplets (t, c, v) -> tokens = value embedding + time embedding + channel embedding.

    forward(t [B, N] float, c [B, N] long, v [B, N] float (z-units), mask [B, N] bool or None)
    -> [B, N, d_model]; padded slots are zeros.
    query(t [B, M], c [B, M], mask or None) -> [B, M, d_model]: the same time and channel embeddings
    plus a learned "query" vector in place of the value embedding.

    `time_enc` must map t [...] -> [..., time_dim]; default `LearnedFourierTime(time_dim, scale=time_scale)`.
    Set `time_scale` to the context span (task.context_length) so times are about in [-1, 1].
    """

    def __init__(self, n_channels: int, d_model: int, time_dim: int = 16, time_scale: float = 1.0,
                 time_enc: nn.Module | None = None):
        super().__init__()
        self.time_enc = time_enc if time_enc is not None else LearnedFourierTime(time_dim, scale=time_scale)
        self.time_proj = nn.Linear(time_dim, d_model)
        self.value = nn.Linear(1, d_model)
        self.query_vec = nn.Parameter(torch.zeros(d_model))
        self.chan = ChannelEmbedding(n_channels, d_model)

    def _tc(self, t, c):
        return self.time_proj(self.time_enc(t)) + self.chan(c)

    def forward(self, t, c, v, mask=None):
        x = self._tc(t, c) + self.value(v.unsqueeze(-1))
        return x if mask is None else x * mask.unsqueeze(-1).to(x.dtype)

    def query(self, t, c, mask=None):
        x = self._tc(t, c) + self.query_vec
        return x if mask is None else x * mask.unsqueeze(-1).to(x.dtype)


class GridPatchEmbedding(nn.Module):
    """Channel-independent patches of a dense grid with a mask.

    forward(x [B, L, C] (z-units, any value where missing), mask [B, L, C] bool or None) ->
    (tokens [B, C, P, d_model], patch_mask [B, C, P] bool (True if the patch has an observation),
    patch_t [P] float: centre of each patch in steps relative to the origin, context steps -L..-1).
    P = ceil((L - patch_len) / stride) + 1; the end is zero-padded (masked) when L does not fit.
    Each patch is embedded from its masked values and its mask (2 * patch_len inputs), so missing
    entries never leak their placeholder value.
    """

    def __init__(self, patch_len: int, stride: int, d_model: int):
        super().__init__()
        self.P, self.S = int(patch_len), int(stride)
        self.proj = nn.Linear(2 * self.P, d_model)

    def n_patches(self, L: int) -> int:
        return max(1, math.ceil(max(L - self.P, 0) / self.S) + 1)

    def forward(self, x, mask=None):
        L = x.shape[1]
        m = torch.ones_like(x, dtype=torch.bool) if mask is None else mask
        n = self.n_patches(L)
        extra = (n - 1) * self.S + self.P - L
        xv, mv = (x * m).transpose(1, 2), m.transpose(1, 2).to(x.dtype)  # [B, C, L]
        if extra > 0:
            xv = nn.functional.pad(xv, (0, extra))
            mv = nn.functional.pad(mv, (0, extra))
        xp, mp = xv.unfold(-1, self.P, self.S), mv.unfold(-1, self.P, self.S)  # [B, C, n, P]
        tok = self.proj(torch.cat([xp, mp], -1))
        starts = torch.arange(n, device=x.device, dtype=x.dtype) * self.S
        patch_t = starts + (self.P - 1) / 2 - L
        return tok, mp.amax(-1) > 0, patch_t


def pad(seqs: list[torch.Tensor], value: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """List of B tensors [n_i, ...] -> (padded [B, max n_i, ...], mask [B, max n_i] bool)."""
    n = max([1] + [len(s) for s in seqs])
    ref = seqs[0]
    out = torch.full((len(seqs), n, *ref.shape[1:]), value, dtype=ref.dtype, device=ref.device)
    mask = torch.zeros(len(seqs), n, dtype=torch.bool, device=ref.device)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
        mask[i, :len(s)] = True
    return out, mask


def unpad(x: torch.Tensor, mask: torch.Tensor) -> list[torch.Tensor]:
    """Padded [B, N, ...] and mask [B, N] -> list of B tensors [n_i, ...] with the real entries."""
    return [x[i][mask[i]] for i in range(x.shape[0])]
