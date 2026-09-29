"""Online system identification from the app's hit flags (TCP only).

Per packet the actor knows the command the app displays (the last one sent >= 10 ms before), the green snapshot g,
its velocity v, and the per-axis hit flags. The scoring model (recovered from the block diagram, validated offline:
94-99.8 % flag agreement, scripts/sysid_lead.py) is, per axis,

    hit  <=>  | cmd - (g + v * tau) - off - c |  <  W

with tau the snapshot lag, off the known size offset, c the unknown extra offset (a blind size change moves it) and W
the tolerance 2T. For a fixed tau, r = cmd - g - v * tau - off is a known number per packet, and the best interval
[c - W, c + W] is the one maximising (hits inside) + (misses outside): with packets sorted by r and weights +1 for a
hit, -1 for a miss, that is the maximum-sum contiguous run (Kadane), O(N log N) per tau. A grid of tau values and
both axes costs a few ms every `every_s` on the laptop.

Estimates are only accepted when the window holds enough hits AND misses on an axis (otherwise the interval's edges
are not observable: all-hits means "already inside", all-misses means "lost", which the fast offset layer's search
handles). Accepted estimates are smoothed (EMA).
"""
from __future__ import annotations

from collections import deque

import numpy as np


def best_interval(r: np.ndarray, hit: np.ndarray) -> tuple[float, float, int]:
    """Interval [lo, hi] over sorted r maximising sum(+1 hit inside, -1 miss inside); returns (centre, half, score)."""
    order = np.argsort(r)
    rs, w = r[order], np.where(hit[order], 1, -1)
    best, cur, s0, bs, be = -10**9, 0, 0, 0, 0
    for i, x in enumerate(w):  # Kadane
        if cur <= 0:
            cur, s0 = int(x), i
        else:
            cur += int(x)
        if cur > best:
            best, bs, be = cur, s0, i
    lo, hi = rs[bs], rs[be]
    return float(0.5 * (lo + hi)), float(0.5 * (hi - lo)), int(best)


class FlagFit:
    def __init__(self, window: int = 900, every_s: float = 1.0, taus_ms=tuple(range(0, 151, 10)),
                 min_hits: int = 30, min_misses: int = 15, ema: float = 0.5, w_floor: float = 0.5) -> None:
        self.window = int(window)
        self.every_s = float(every_s)
        self.taus = np.asarray(taus_ms, float)
        self.min_hits, self.min_misses = int(min_hits), int(min_misses)
        self.ema = float(ema)
        self.w_floor = float(w_floor)
        self._buf: deque[tuple[float, float, float, float, float, float, bool, bool]] = deque(maxlen=self.window)
        self._t_last = -1e9
        self.c = np.zeros(2)            # extra offset per axis (px)
        self.W = np.full(2, np.nan)     # tolerance per axis (px)
        self.tau_ms = float("nan")
        self.n_fits = 0
        self.accepted = [False, False]
        self.relaxed = [False, False]

    def on_packet(self, t_s: float, cmd: tuple[float, float] | None, g: tuple[float, float], v_px_ms: tuple[float, float],
                  off: float, ex: bool, ey: bool) -> None:
        if cmd is None:
            return
        self._buf.append((cmd[0] - g[0] - off, cmd[1] - g[1] - off, v_px_ms[0], v_px_ms[1], t_s, 0.0, not ex, not ey))
        if t_s - self._t_last >= self.every_s and len(self._buf) >= self.min_hits + self.min_misses:
            self._t_last = t_s
            self._fit()

    def _fit(self) -> None:
        B = np.asarray(self._buf, float)
        base = B[:, 0:2]
        v = B[:, 2:4]
        hits = B[:, 6:8] > 0.5
        n_hit = hits.sum(0)
        n_miss = len(B) - n_hit
        ok = (n_hit >= self.min_hits) & (n_miss >= self.min_misses)
        self.accepted = [bool(ok[0]), bool(ok[1])]
        # nearly all hits: the interval's edges are not observable, but every hit lies inside it, so the hits' spread
        # around the current centre is a lower bound on W. Without it W stayed at the last tight cell's value (Run A /
        # blind 4, 29 Sep: 2.2 px carried from 500/50 into 200/30, true 36 px)
        self.relaxed = [False, False]
        tau0 = 50.0 if np.isnan(self.tau_ms) else self.tau_ms
        for ax in (0, 1):
            if not ok[ax] and n_hit[ax] >= self.min_hits and n_miss[ax] < self.min_misses:
                r = base[hits[:, ax], ax] - v[hits[:, ax], ax] * tau0
                lb = float(np.percentile(np.abs(r - self.c[ax]), 98))
                if np.isnan(self.W[ax]) or self.W[ax] < lb:
                    self.W[ax] = lb
                    self.relaxed[ax] = True
        if not ok.any():
            if any(self.relaxed):
                self.n_fits += 1
            return
        best = None
        for tau in self.taus:
            r = base - v * tau  # cmd - (g + v tau) - off
            res = [best_interval(r[:, ax], hits[:, ax]) if ok[ax] else (0.0, np.nan, 0) for ax in (0, 1)]
            score = sum(x[2] for x in res)
            if best is None or score > best[0]:
                best = (score, tau, res)
        _, tau, res = best
        a = self.ema
        self.tau_ms = tau if np.isnan(self.tau_ms) else (1 - a) * self.tau_ms + a * tau
        for ax in (0, 1):
            if ok[ax]:
                c, half, _ = res[ax]
                self.c[ax] = (1 - a) * self.c[ax] + a * c
                w = max(half, self.w_floor)
                self.W[ax] = w if np.isnan(self.W[ax]) else (1 - a) * self.W[ax] + a * w
        self.n_fits += 1

    def reset(self) -> None:
        """Drop the window (the fast layer lost the target: old hits describe an offset that no longer holds)."""
        self._buf.clear()
        self.accepted = [False, False]

    def tolerance_px(self) -> float:
        return float(np.nanmin(self.W)) if np.isfinite(self.W).any() else float("nan")
