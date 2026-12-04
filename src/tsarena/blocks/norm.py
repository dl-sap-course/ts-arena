"""Normalization: masked reversible instance normalization and a masked layer norm."""

from __future__ import annotations

import torch
from torch import nn


class RevIN(nn.Module):
    """Reversible instance normalization with masks, per window and channel.

    Statistics are the mean and standard deviation of the observed context entries of each
    (window, channel); a channel with fewer than 2 observations uses std 1 (and mean 0 if it has
    none), i.e. it keeps the loop's z-units. Optional learned affine per channel.

    Grid view: `x_n, stats = revin.normalize(x [B, L, C], mask [B, L, C])`; then
    `revin.denormalize(y [B, H, C] or [B, H, C, Q], stats)`.
    Obs view: `v_n, stats = revin.normalize_obs(v [B, N], c [B, N], mask [B, N])`; then
    `revin.denormalize_obs(y [B, M] or [B, M, Q], q_c [B, M], stats)`.
    `stats = (mean [B, C], std [B, C])`, in z-units. Padded entries are 0 in the normalized output.
    `denormalize(normalize(x))` returns x on observed entries (exact up to float error).
    """

    def __init__(self, n_channels: int, affine: bool = True, eps: float = 1e-5):
        super().__init__()
        self.C, self.eps = int(n_channels), float(eps)
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(self.C))
            self.bias = nn.Parameter(torch.zeros(self.C))

    def _stats(self, s1, s2, n):
        mean = s1 / n.clamp_min(1)
        var = (s2 / n.clamp_min(1) - mean ** 2).clamp_min(0)
        std = torch.where(n >= 2, (var + self.eps).sqrt(), torch.ones_like(var))
        return torch.where(n > 0, mean, torch.zeros_like(mean)), std

    def _w(self):
        return (self.weight, self.bias) if self.affine else (None, None)

    def normalize(self, x, mask=None):
        m = torch.ones_like(x) if mask is None else mask.to(x.dtype)
        mean, std = self._stats((x * m).sum(1), (x * x * m).sum(1), m.sum(1))
        z = (x - mean[:, None]) / std[:, None]
        w, b = self._w()
        if w is not None:
            z = z * w + b
        return z * m, (mean, std)

    def denormalize(self, y, stats):
        mean, std = stats
        extra = (1,) * (y.dim() - 3)  # one more axis for quantiles
        B, C = mean.shape
        if self.affine:
            y = (y - self.bias.view(1, 1, C, *extra)) / (self.weight.view(1, 1, C, *extra) + self.eps ** 2)
        return y * std.view(B, 1, C, *extra) + mean.view(B, 1, C, *extra)

    def normalize_obs(self, v, c, mask):
        C = self.C
        cc = c.clamp(0, C - 1)
        m = mask.to(v.dtype)
        z = torch.zeros(v.shape[0], C, dtype=v.dtype, device=v.device)
        n = z.scatter_add(1, cc, m)
        s1 = z.scatter_add(1, cc, v * m)
        s2 = z.scatter_add(1, cc, v * v * m)
        mean, std = self._stats(s1, s2, n)
        out = (v - mean.gather(1, cc)) / std.gather(1, cc)
        w, b = self._w()
        if w is not None:
            out = out * w[cc] + b[cc]
        return out * m, (mean, std)

    def denormalize_obs(self, y, q_c, stats):
        mean, std = stats
        qc = q_c.clamp(0, self.C - 1)
        mu, sd = mean.gather(1, qc), std.gather(1, qc)
        w, b = self._w()
        if y.dim() == 3:
            mu, sd = mu.unsqueeze(-1), sd.unsqueeze(-1)
        if w is not None:
            wq, bq = w[qc], b[qc]
            if y.dim() == 3:
                wq, bq = wq.unsqueeze(-1), bq.unsqueeze(-1)
            y = (y - bq) / (wq + self.eps ** 2)
        return y * sd + mu


class MaskedLayerNorm(nn.Module):
    """LayerNorm over the feature axis that leaves padded tokens at exactly 0.

    forward(x [..., T, d], mask [..., T] bool or None) -> same shape. Each real token is normalized
    on its own features, so padded tokens never affect real ones; their output is 0 (not the bias),
    which keeps sums and poolings over tokens clean.
    """

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=eps)

    def forward(self, x, mask=None):
        y = self.norm(x)
        return y if mask is None else y * mask.unsqueeze(-1).to(y.dtype)
