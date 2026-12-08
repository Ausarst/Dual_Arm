"""IMU sample buffer and interpolation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


@dataclass
class IMUSample:
    stamp: float
    gyro: np.ndarray       # rad/s
    accel: np.ndarray      # m/s^2


class IMUBuffer:
    def __init__(self, samples: Optional[Sequence[IMUSample]] = None):
        self.samples: List[IMUSample] = sorted(
            list(samples or []), key=lambda s: s.stamp)

    def append(self, sample: IMUSample):
        self.samples.append(sample)
        self.samples.sort(key=lambda s: s.stamp)

    def slice(self, t0: float, t1: float) -> List[IMUSample]:
        return [s for s in self.samples if t0 - 1e-9 <= s.stamp <= t1 + 1e-9]

    def interpolate(self, stamp: float) -> Optional[IMUSample]:
        if not self.samples:
            return None
        if stamp < self.samples[0].stamp - 1e-9:
            return None
        if stamp > self.samples[-1].stamp + 1e-9:
            return None
        lo, hi = 0, len(self.samples) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self.samples[mid].stamp < stamp:
                lo = mid + 1
            else:
                hi = mid
        i = lo
        if i == 0:
            return self.samples[0]
        a, b = self.samples[i - 1], self.samples[i]
        span = b.stamp - a.stamp
        if span <= 1e-12:
            return a
        alpha = (stamp - a.stamp) / span
        return IMUSample(
            stamp=stamp,
            gyro=(1.0 - alpha) * a.gyro + alpha * b.gyro,
            accel=(1.0 - alpha) * a.accel + alpha * b.accel,
        )
