"""Bridge task: a regular series served in the irregular format.

The context (L grid steps) is thinned per window by one random sampler (MCAR,
multi-rate or outages; observed share about 25-75%), with a published seed, so the schedules are
reproducible. Targets are the dense grid of every channel over the next H steps. Times are in
grid steps relative to the forecast origin (context -L..-1, queries 0..H-1). Our own code.
"""

from __future__ import annotations

import numpy as np

from . import irregular
from .obsset import Series
from .windows import Window

BRIDGE_SEED = 20261107  # published: anyone can rebuild the same schedules
SAMPLERS = ("mcar", "multirate", "outages")


def schedule(L: int, C: int, rng) -> irregular.Schedule:
    kind = SAMPLERS[int(rng.integers(len(SAMPLERS)))]
    if kind == "mcar":
        return irregular.mcar(L, C, rng, rate=float(rng.uniform(0.25, 0.75)))
    if kind == "multirate":
        return irregular.multirate(L, C, rng, max_factor=4)
    return irregular.outages(L, C, rng, base_rate=float(rng.uniform(0.5, 0.85)), max_frac=0.3)


def bridge_windows(x: np.ndarray, L: int, H: int, stride: int, split_ix: int, seed: int = BRIDGE_SEED):
    """Windows over one dense split segment x [T, C]; rng per window = (seed, split, start)."""
    C = x.shape[1]
    t_ctx = np.arange(-L, 0, dtype=np.float64)
    qt = np.repeat(np.arange(H, dtype=np.float64), C)
    qc = np.tile(np.arange(C, dtype=np.int16), H)
    out = []
    for s in range(0, len(x) - L - H + 1, stride):
        rng = np.random.default_rng([seed, split_ix, s])
        ctx = x[s:s + L].astype(np.float64)
        sched = schedule(L, C, rng)
        obs = irregular.apply_schedule(t_ctx, ctx, sched)
        fut = x[s + L:s + L + H].ravel()
        ok = np.isfinite(fut)
        out.append(Window(Series(obs.t, obs.c, obs.v), qt[ok], qc[ok], fut[ok].astype(np.float32),
                          t_start=-float(L), t_split=0.0))
    return out
