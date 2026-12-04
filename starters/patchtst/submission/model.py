"""Small PatchTST starter (Nie et al., ICLR 2023, arXiv 2211.14730), written from the paper.

Channel-independent: each channel is cut into patches (length 16, stride 8), embedded, passed through
a 3-layer Transformer encoder, and a linear head maps the flattened patch tokens to H x 9 quantiles.
Instance normalization (RevIN without affine parameters) over the observed context. Grid view on
regular tasks; binned obs view on irregular tasks.
"""

import torch
from torch import nn

from tsarena.api import GridBatch
from tsarena.views import grid_to_queries, obs_to_grid


def config(task):
    if task.regime == "regular":
        L, H = int(task.context_length), int(task.horizon)
        view = "grid"
    else:
        L = 64 if task.max_obs_per_window <= 4096 else 128
        H = max(4, min(64, int(round(L * task.horizon / task.context_length))))
        view = "obs"
    patch = 16 if L >= 32 else max(2, L // 2)
    return {"view": view, "L": L, "H": H, "patch": patch, "stride": max(1, patch // 2), "d_model": 64,
            "n_layers": 3, "n_heads": 4, "dropout": 0.1, "batch_size": 32, "lr": 5e-4}


class PatchTST(nn.Module):
    def __init__(self, cfg, task):
        super().__init__()
        self.L, self.H, self.Q = cfg["L"], cfg["H"], len(task.quantile_levels)
        self.C = task.n_channels
        self.P, self.S, d = cfg["patch"], cfg["stride"], cfg["d_model"]
        self.n_patch = (self.L - self.P) // self.S + 2  # one extra patch from end padding
        self.ctx_span, self.hor_span = float(task.context_length), float(task.horizon)
        self.embed = nn.Linear(2 * self.P, d)  # values and observed-mask of a patch
        self.pos = nn.Parameter(torch.randn(self.n_patch, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, cfg["n_heads"], 2 * d, cfg["dropout"], batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg["n_layers"], enable_nested_tensor=False)
        self.head = nn.Linear(self.n_patch * d, self.H * self.Q)

    def core(self, x, mask):  # [B, L, C] -> [B, H, C, Q]
        B, L, C = x.shape
        m = mask.float()
        n = m.sum(1, keepdim=True).clamp_min(1)
        mu = (x * m).sum(1, keepdim=True) / n
        sd = (((x - mu) ** 2 * m).sum(1, keepdim=True) / n).sqrt().clamp_min(1e-2)
        z = (x - mu) / sd * m
        z = torch.cat([z, z[:, -1:].expand(-1, self.S, -1)], 1)
        mm = torch.cat([m, m[:, -1:].expand(-1, self.S, -1)], 1)
        zp = z.permute(0, 2, 1).unfold(-1, self.P, self.S)  # [B, C, n_patch, P]
        mp = mm.permute(0, 2, 1).unfold(-1, self.P, self.S)
        tok = self.embed(torch.cat([zp, mp], -1)).reshape(B * C, self.n_patch, -1) + self.pos
        h = self.encoder(tok).reshape(B, C, -1)
        out = self.head(h).view(B, C, self.H, self.Q).transpose(1, 2)  # [B, H, C, Q]
        return out * sd.unsqueeze(-1) + mu.unsqueeze(-1)

    def forward(self, b):
        if isinstance(b, GridBatch):
            return self.core(b.x, b.mask)
        x, m = obs_to_grid(b, self.C, self.L, -self.ctx_span, 0.0)
        return grid_to_queries(self.core(x, m), b, 0.0, self.hor_span)


def build_model(cfg, task):
    return PatchTST(cfg, task)
