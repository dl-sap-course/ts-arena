"""Observation-schedule samplers that thin a regular grid (used by the public bridge task). Our own code."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .obsset import Series


@dataclass
class Schedule:
    mask: np.ndarray  # bool [T, C]
    sampler: str = ""


def _ensure_one(mask, rng):
    """At least one observation per channel."""
    for c in np.nonzero(~mask.any(0))[0]:
        mask[rng.integers(mask.shape[0]), c] = True
    return mask


def mcar(T, C, rng, rate):
    return Schedule(_ensure_one(rng.random((T, C)) < rate, rng), sampler=f"mcar({rate:.2f})")


def multirate(T, C, rng, max_factor):
    mask = np.zeros((T, C), bool)
    for c in range(C):
        k = int(rng.integers(1, max_factor + 1))
        mask[int(rng.integers(k))::k, c] = True
    return Schedule(_ensure_one(mask, rng), sampler="multirate")


def outages(T, C, rng, max_frac, base_rate):
    mask = rng.random((T, C)) < base_rate
    n_blocks = int(rng.integers(1, 5))
    for _ in range(n_blocks):
        L = int(rng.integers(1, max(2, int(max_frac * T))))
        s = int(rng.integers(0, max(1, T - L)))
        if rng.random() < 0.5:
            mask[s:s + L] = False
        else:
            mask[s:s + L, int(rng.integers(C))] = False
    return Schedule(_ensure_one(mask, rng), sampler="outages")


def apply_schedule(t, x, sched: Schedule, sid: str = "") -> Series:
    """Observed points of a dense series under a schedule."""
    ti, ci = np.nonzero(sched.mask & np.isfinite(x))
    return Series(t[ti], ci, x[ti, ci], sid=sid)
