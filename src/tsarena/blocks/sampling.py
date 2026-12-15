"""Helpers for sampling-based heads (diffusion, flow matching, VAEs, mixtures sampled at test time).

The runner re-predicts a random subset of test windows in a fresh process (inside their original batches,
after a warm-up call) and compares them with the first predictions (the statelessness check); a window's
prediction may not depend on the other windows in its batch (RULES § 7). A model that samples its noise from
the global random state gives different samples there and fails the check. Two rules make sampling
repeatable and per-window:

1. draw the noise from a fixed seed (`fixed_noise`), not from the global random state;
2. give the noise a shape that does not depend on the batch: one noise bank per window slot, shared by
   every window of the batch (for example `[n_samples, task.max_queries_per_window]`, sliced to the
   batch's padded length, or `[n_samples, H, C]` on the grid view).

`samples_to_quantiles` turns the samples into the Q sorted quantiles the loop expects.
Recipe: docs/cookbook.md "Sampling heads (diffusion, flow matching)".
"""

from __future__ import annotations

import torch

from ..api import QUANTILE_LEVELS


def fixed_noise(*shape: int, seed: int = 0, device=None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Standard normal noise of `shape`, identical on every call and every machine for the same seed.

    Drawn on the CPU from a generator seeded with `seed`, then moved to `device`. Build it once in
    `__init__` and keep it as a non-persistent buffer (`self.register_buffer("noise", fixed_noise(...),
    persistent=False)`), or call it inside `forward`; both are repeatable."""
    g = torch.Generator().manual_seed(int(seed))
    return torch.randn(*shape, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)


def samples_to_quantiles(samples: torch.Tensor, levels=QUANTILE_LEVELS, dim: int = 0) -> torch.Tensor:
    """Empirical quantiles of `samples` along `dim` (linear interpolation, as `torch.quantile`).

    samples [..., S, ...] with S samples along `dim` -> [..., Q] with the sample axis removed and the
    quantile axis last, sorted (non-crossing). Computed in float32 and returned in the input dtype.
    Works for any size (`torch.quantile` refuses inputs above 16 M elements)."""
    x = samples.float().movedim(dim, -1).sort(-1).values  # [..., S]
    s = x.shape[-1]
    if s < 1:
        raise ValueError("samples_to_quantiles needs at least one sample")
    pos = torch.tensor([float(q) for q in levels], device=x.device) * (s - 1)
    lo = pos.floor().long().clamp(0, s - 1)
    hi = (lo + 1).clamp(max=s - 1)
    w = pos - lo.float()
    q = x[..., lo] * (1 - w) + x[..., hi] * w
    return q.sort(-1).values.to(samples.dtype)
