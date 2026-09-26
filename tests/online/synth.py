"""A tiny synthetic app for the online tests: a moving green, a stale snapshot, a command clamp and an apply lag.

Packets carry (g_snapshot, |g_snapshot - blue|, flags) like the real app's bytes 0-17.
"""
from __future__ import annotations

import math
import random
from collections import deque

from chase.protocol import Observation


def tri(t: float, lo: float, hi: float, period: float) -> float:
    ph = (t % period) / period
    return lo + (hi - lo) * (2 * ph if ph < 0.5 else 2 - 2 * ph)


class SynthApp:
    def __init__(self, clamp_hi=(673, 688), lo=(28, 28), lag_ms=10.0, lag_jitter_ms: float = 0.0, snap_ms=40.0,
                 green=None, apply=True, seed: int = 0, two_T: float = 37.6, off: int = 8) -> None:
        self.clamp_hi, self.lo = clamp_hi, lo
        self.lag_ms, self.lag_jitter_ms = float(lag_ms), float(lag_jitter_ms)
        self.snap_ms = float(snap_ms)
        self.green = green or (lambda t: (tri(t, 400, 1000, 6100.0), tri(t, 100, 650, 4300.0)))
        self.apply = apply
        self.rng = random.Random(seed)
        self.pending: deque[tuple[float, int, int]] = deque()  # (t_apply_ms, x, y)
        self.blue = (300, 300)
        self.snap = (0, 0)
        self.t_snap = -1e9
        self.two_T, self.off = two_T, off
        self.n_oob = 0

    def send(self, t_ms: float, x: int, y: int) -> None:
        if not (self.lo[0] <= x <= self.clamp_hi[0] and self.lo[1] <= y <= self.clamp_hi[1]):
            self.n_oob += 1
        lag = self.lag_ms + (self.rng.uniform(-1, 1) * self.lag_jitter_ms if self.lag_jitter_ms else 0.0)
        t_apply = max(t_ms + lag, self.pending[-1][0] if self.pending else -1e9)  # in order
        self.pending.append((t_apply, int(x), int(y)))

    def packet(self, t_ms: float) -> Observation:
        while self.pending and self.pending[0][0] <= t_ms:
            _, x, y = self.pending.popleft()
            if self.apply:
                self.blue = (min(max(x, self.lo[0]), self.clamp_hi[0]), min(max(y, self.lo[1]), self.clamp_hi[1]))
        if t_ms - self.t_snap >= self.snap_ms:
            gx, gy = self.green(t_ms)
            self.snap = (round(gx), round(gy))
            self.t_snap = t_ms
        gx, gy = self.green(t_ms)
        bx, by = self.blue
        ex = abs(gx + self.off - bx) >= self.two_T
        ey = abs(gy + self.off - by) >= self.two_T
        return Observation(self.snap[0], self.snap[1], abs(self.snap[0] - bx), abs(self.snap[1] - by), ex, ey)


def circle_green(t: float) -> tuple[float, float]:
    return 700 + 350 * math.cos(t / 900.0), 380 + 250 * math.sin(t / 700.0)
