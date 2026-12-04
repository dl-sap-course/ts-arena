"""Constant starter: per channel N(last value, context std) at the 9 quantile levels.

Written for the tsarena API (our own code). The quantile
offsets (in units of the context std) and a scale are trainable, so the loop has something to fit;
at initialization the model equals the probabilistic constant forecast. View: obs on every task.
"""

import torch
from torch import nn

# normal quantiles at 0.1 ... 0.9
Z = [-1.2816, -0.8416, -0.5244, -0.2533, 0.0, 0.2533, 0.5244, 0.8416, 1.2816]


def config(task):
    return {"view": "obs", "batch_size": 64, "lr": 1e-2, "patience": 5}


class Constant(nn.Module):
    def __init__(self, n_channels):
        super().__init__()
        self.C = n_channels
        self.offset = nn.Parameter(torch.tensor(Z))
        self.log_scale = nn.Parameter(torch.zeros(1))

    def forward(self, b):
        C = self.C
        m = b.ctx_mask.float()
        onehot = torch.nn.functional.one_hot(b.ctx_c.clamp(0, C - 1), C).float() * m.unsqueeze(-1)  # [B,N,C]
        n = onehot.sum(1)  # [B,C]
        s1 = (onehot * b.ctx_v.unsqueeze(-1)).sum(1)
        s2 = (onehot * b.ctx_v.unsqueeze(-1) ** 2).sum(1)
        mean = s1 / n.clamp_min(1)
        std = ((s2 / n.clamp_min(1) - mean ** 2).clamp_min(0)).sqrt()
        std = torch.where(n >= 2, std.clamp_min(1e-3), torch.ones_like(std))
        # last observation per channel: the latest time among real observations
        t = torch.where(onehot > 0, b.ctx_t.unsqueeze(-1).expand_as(onehot), torch.full_like(onehot, -1e30))
        last_i = t.argmax(1)  # [B,C]
        last = torch.gather(b.ctx_v.unsqueeze(-1).expand_as(onehot), 1, last_i.unsqueeze(1)).squeeze(1)
        last = torch.where(n > 0, last, torch.zeros_like(last))
        qc = b.q_c.clamp(0, C - 1)
        loc = torch.gather(last, 1, qc)  # [B,M]
        sc = torch.gather(std, 1, qc)
        return loc.unsqueeze(-1) + sc.unsqueeze(-1) * self.log_scale.exp() * self.offset


def build_model(cfg, task):
    return Constant(task.n_channels)
