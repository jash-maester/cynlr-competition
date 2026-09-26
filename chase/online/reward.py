"""Per-packet reward and the per-control-step mean (online SAC).

    r_packet = -(ex + ey) / 2 - lam * min((|b8| + |b9|) / (2 * 2T), cap)
    r_step   = mean of r_packet over the packets received during the control step

ex / ey are the app's live per-axis miss flags (bytes 16-17, True = miss), b8 / b9 are bytes 8-15
(|green_snapshot - blue| per axis) and 2T is the per-axis tolerance half-width
(T = (0.1 * size + 56 * (1 - (speed - 100) / 400)) / 2.5; 2T = 37.6 px at speed 200 / size 50).
"""
from __future__ import annotations

import numpy as np


def green_size(size_pct: float) -> int:
    """Sg = round-half-even(0.56 * Size%)."""
    return int(np.rint(0.56 * float(size_pct)))


def tolerance_T(speed: float, size_pct: float) -> float:
    return (0.1 * float(size_pct) + 56.0 * (1.0 - (float(speed) - 100.0) / 400.0)) / 2.5


def size_offset(size_pct: float, blue_size: int = 20) -> int:
    """Ideal blue = green + (Sg - Sb) per axis."""
    return green_size(size_pct) - int(blue_size)


def packet_reward(ex: bool, ey: bool, b8: float, b9: float, two_T: float, lam: float = 0.1,
                  cap: float = 3.0) -> float:
    shaping = min((abs(float(b8)) + abs(float(b9))) / (2.0 * float(two_T)), float(cap))
    return -(float(bool(ex)) + float(bool(ey))) / 2.0 - float(lam) * shaping


class StepReward:
    """Accumulates packet rewards between two control ticks. `take()` returns their mean and resets; with no packet
    in the step it repeats the last packet's reward (the app state is unchanged as far as we can tell)."""

    __slots__ = ("_last", "_n", "_sum", "cap", "lam", "two_T")

    def __init__(self, two_T: float, lam: float = 0.1, cap: float = 3.0) -> None:
        self.two_T, self.lam, self.cap = float(two_T), float(lam), float(cap)
        self._sum = 0.0
        self._n = 0
        self._last = 0.0

    def add(self, ex: bool, ey: bool, b8: float, b9: float) -> float:
        r = packet_reward(ex, ey, b8, b9, self.two_T, self.lam, self.cap)
        self._sum += r
        self._n += 1
        self._last = r
        return r

    @property
    def pending(self) -> int:
        return self._n

    def take(self) -> float:
        r = self._sum / self._n if self._n else self._last
        self._sum, self._n = 0.0, 0
        return float(r)
