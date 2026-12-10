"""Minimal working submission built from `tsarena.blocks`: a small latent-set Transformer.

It uses the observation-set view, which exists for both regimes, so the same code runs on regular and
irregular tasks:

1. RevIN normalizes the context values per (window, channel).
2. ObsTokenizer turns each observation (time, channel, value) into a token.
3. A few learned latent tokens read the context (CrossAttentionBlock), mix among themselves
   (TransformerBlock), and each query (time, channel) reads the latents (CrossAttentionBlock).
   The latents keep the cost linear in the number of observations.
4. MonotoneQuantileHead outputs the 9 quantiles at QUANTILE_LEVELS without crossing, and RevIN maps
   them back to z-units.

Replace it with your own design. Look for the TODO markers. Rules: RULES.md; API: docs/api.md;
blocks: docs/blocks.md.
"""

from __future__ import annotations

import torch
from torch import nn

from tsarena.api import GridBatch, ObsBatch, TaskSpec
from tsarena.blocks import (
    CrossAttentionBlock,
    MonotoneQuantileHead,
    ObsTokenizer,
    RevIN,
    TransformerBlock,
)


def config(task: TaskSpec) -> dict:
    """Per-task settings. May read TaskSpec fields through arithmetic and thresholds only.

    No exact-value tests (except n_channels == 1) and no dataset names. Justify each threshold
    in your report.
    """
    # TODO: your own rules. Example of an allowed threshold: more latents for long contexts.
    n_latents = 16 if task.max_obs_per_window <= 4096 else 32
    return {
        "view": "obs",  # TODO: try "grid" on regular tasks ("grid" in task.views)
        "d_model": 32,
        "n_heads": 4,
        "n_latents": n_latents,
        "dropout": 0.0,
        "lr": 1e-3,
        "batch_size": 32,
        "time_scale": max(1.0, float(task.context_length)),
    }


class LatentSetModel(nn.Module):
    def __init__(self, cfg: dict, task: TaskSpec):
        super().__init__()
        d, h, p = cfg["d_model"], cfg["n_heads"], cfg["dropout"]
        self.revin = RevIN(task.n_channels)
        self.tok = ObsTokenizer(task.n_channels, d, time_dim=16, time_scale=cfg["time_scale"])
        self.latents = nn.Parameter(torch.randn(cfg["n_latents"], d) * 0.02)
        self.read = CrossAttentionBlock(d, h, ff_mult=2, dropout=p)  # latents <- context
        self.mix = TransformerBlock(d, h, ff_mult=2, dropout=p)  # latents <-> latents
        self.decode = CrossAttentionBlock(d, h, ff_mult=2, dropout=p)  # queries <- latents
        self.head = MonotoneQuantileHead(d, task.quantile_levels, hidden=d)
        # TODO: more layers, attention between observations, time-aware latents, synthetic data, ...

    def forward(self, batch) -> torch.Tensor:
        if isinstance(batch, GridBatch):
            raise TypeError("this template uses the 'obs' view; set cfg['view'] = 'obs'")
        b: ObsBatch = batch
        v, stats = self.revin.normalize_obs(b.ctx_v, b.ctx_c, b.ctx_mask)
        ctx = self.tok(b.ctx_t, b.ctx_c, v, b.ctx_mask)  # [B, N, d]
        lat = self.latents.expand(ctx.shape[0], -1, -1)  # [B, K, d]
        lat = self.mix(self.read(lat, ctx, b.ctx_mask))
        q = self.decode(self.tok.query(b.q_t, b.q_c), lat)  # [B, M, d]
        return self.revin.denormalize_obs(self.head(q), b.q_c, stats)  # [B, M, Q], z-units


def build_model(cfg: dict, task: TaskSpec) -> nn.Module:
    """Build the model from cfg and the task. All state lives in parameters and buffers."""
    return LatentSetModel(cfg, task)


# Optional hooks (delete the leading underscore to activate one):
# def loss(pred, target, mask): ...                 # default: pinball loss over QUANTILE_LEVELS
# def configure_optimizers(model, cfg): ...         # default: AdamW + warmup and cosine on training progress
# def synthetic_batches(cfg, task, rng): ...        # optional generated data; counts toward the epoch cap
