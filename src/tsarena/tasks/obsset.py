"""Observation-set series: flat (t, channel, value) triplets. Our own code."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Series:
    """One multivariate series as flat observation triplets, sorted by time then channel."""

    t: np.ndarray  # float64 [N]
    c: np.ndarray  # int16 [N] channel index
    v: np.ndarray  # float32 [N]
    sid: str = ""
    static: dict = field(default_factory=dict)

    def __post_init__(self):
        order = np.lexsort((self.c, self.t))
        self.t = np.asarray(self.t, np.float64)[order]
        self.c = np.asarray(self.c, np.int16)[order]
        self.v = np.asarray(self.v, np.float32)[order]

    def __len__(self) -> int:
        return len(self.t)

    def window(self, t0: float, t1: float, closed_right: bool = False) -> Series:
        """Observations with t0 <= t < t1 (or <= t1 if closed_right)."""
        sel = (self.t >= t0) & ((self.t <= t1) if closed_right else (self.t < t1))
        return Series(self.t[sel], self.c[sel], self.v[sel], sid=self.sid, static=self.static)
