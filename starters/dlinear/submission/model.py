"""DLinear starter (Zeng et al., AAAI 2023, arXiv 2205.13504), written from the paper for tsarena.

Moving-average decomposition into trend and remainder, one linear map L -> H*Q for each part,
shared across channels, 9-quantile output trained with pinball loss. Grid view on regular tasks; on
irregular tasks the context is binned to a grid (tsarena.views.obs_to_grid) and each query reads the
horizon bin it falls in (tsarena.views.grid_to_queries).
"""

import torch
from torch import nn

from tsarena.api import GridBatch
from tsarena.views import grid_to_queries, obs_to_grid


def config(task):
    if task.regime == "regular":
        L, H = int(task.context_length), int(task.horizon)
        return {"view": "grid", "L": L, "H": H, "kernel": min(25, L - 1 + L % 2), "batch_size": 32}
    L = 64 if task.max_obs_per_window <= 4096 else 128  # bins over the context span
    H = max(4, min(64, int(round(L * task.horizon / task.context_length))))
    return {"view": "obs", "L": L, "H": H, "kernel": 9, "batch_size": 32}


class DLinear(nn.Module):
    def __init__(self, cfg, task):
        super().__init__()
        self.L, self.H, self.Q = cfg["L"], cfg["H"], len(task.quantile_levels)
        self.C = task.n_channels
        self.k = max(1, cfg["kernel"] | 1)  # odd kernel
        self.ctx_span, self.hor_span = float(task.context_length), float(task.horizon)
        self.trend = nn.Linear(self.L, self.H * self.Q)
        self.season = nn.Linear(self.L, self.H * self.Q)
        self.mask_lin = nn.Linear(self.L, self.H * self.Q)  # lets the model see where data is missing

    def core(self, x, mask):  # x, mask [B, L, C] -> [B, H, C, Q]
        B, L, C = x.shape
        xc = x.transpose(1, 2)  # [B, C, L]
        pad = self.k // 2
        xp = torch.cat([xc[..., :1].expand(-1, -1, pad), xc, xc[..., -1:].expand(-1, -1, pad)], -1)
        trend = torch.nn.functional.avg_pool1d(xp.reshape(B * C, 1, -1), self.k, stride=1).reshape(B, C, L)
        out = self.trend(trend) + self.season(xc - trend) + self.mask_lin(mask.transpose(1, 2).float())
        return out.view(B, C, self.H, self.Q).transpose(1, 2)

    def forward(self, b):
        if isinstance(b, GridBatch):
            return self.core(b.x, b.mask)
        x, m = obs_to_grid(b, self.C, self.L, -self.ctx_span, 0.0)
        return grid_to_queries(self.core(x, m), b, 0.0, self.hor_span)


def build_model(cfg, task):
    return DLinear(cfg, task)
