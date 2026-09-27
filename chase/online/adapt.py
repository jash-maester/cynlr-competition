"""Fast online adaptation of the command offset from the app's own hit flags (plans/11, "online adaptability").

After a change the agent is not told about (a slider move, a new size, a bias), the per-axis hit flags still
outline the new hit interval: the agent knows the offset it used relative to the green snapshot, and the app tells
it, per axis, whether that offset hit. `FastOffset` keeps a per-axis offset c (px) added to every command and moves
it, once per decision, by a reward-weighted step over the last `window` decisions:

    c <- c + (eta / window) * ( sum_k h_k d_k / sum_k h_k  -  mean_k d_k )

with d_k the offset used at decision k (c + sweep + SAC action, all known to the actor) and h_k the share of the
decision's packets that hit on that axis. The step is divided by the window because consecutive decisions reuse
almost the same window: per window, c moves by about eta times the estimated shift (a first version stepped by eta
every decision, 40x the intended gain, and oscillated between its limits). Inside a wide hit interval every decision hits, the two means coincide
and c stays put; at an edge the hits sit on the inner side and c moves inward. This is one step of reward-weighted
regression on a 2-parameter policy, which is why it converges in seconds rather than the minutes SAC gradient
steps take. When an axis loses the green entirely (hit share below `lost_rate` over the window) a slow sweep of
+-`sweep_px` is added on that axis until hits return and the weighted step can pull c toward them.

SAC stays the policy: it sees c and the per-axis hit rates in its state (`context()`), and learns the residual.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np


class FastOffset:
    def __init__(self, window: int = 40, eta: float = 0.5, max_px: float = 45.0, lost_rate: float = 0.2,
                 sweep_px: float = 30.0, sweep_period_s: float = 1.2, min_decisions: int = 10) -> None:
        self.window = int(window)
        self.eta = float(eta)
        self.max_px = float(max_px)
        self.lost_rate = float(lost_rate)
        self.sweep_px = float(sweep_px)
        self.sweep_period_s = float(sweep_period_s)
        self.min_decisions = int(min_decisions)
        self.c = np.zeros(2)
        self._buf: deque[tuple[float, float, float, float]] = deque(maxlen=self.window)
        self._pending: tuple[float, float] | None = None  # offset used by the current decision
        self._n = np.zeros(2)                              # packets / hits since the current decision
        self._h = np.zeros(2)
        self.lost = [False, False]
        self.n_updates = 0

    # -- packets ----------------------------------------------------------------------------------------------
    def on_packet(self, ex: bool, ey: bool) -> None:
        if self._pending is None:
            return
        self._n += 1
        self._h += (not ex, not ey)

    # -- decisions --------------------------------------------------------------------------------------------
    def sweep(self, t_s: float) -> np.ndarray:
        """Search offset for lost axes (x and y out of phase, so a lost pair traces a circle)."""
        ph = 2 * math.pi * t_s / self.sweep_period_s
        return np.array([self.sweep_px * math.sin(ph) if self.lost[0] else 0.0,
                         self.sweep_px * math.cos(ph) if self.lost[1] else 0.0])

    def decide(self, used_offset_px: tuple[float, float]) -> None:
        """Close the previous decision (its packets' hit shares) and open a new one with the offset it uses."""
        if self._pending is not None and self._n[0] > 0:
            hx, hy = self._h / self._n
            self._buf.append((self._pending[0], self._pending[1], float(hx), float(hy)))
            self._update()
        self._pending = (float(used_offset_px[0]), float(used_offset_px[1]))
        self._n[:] = 0
        self._h[:] = 0

    def break_segment(self) -> None:
        """HOLD / probe / mode change: drop the open decision (its packets do not reflect its offset)."""
        self._pending = None
        self._n[:] = 0
        self._h[:] = 0

    def _update(self) -> None:
        if len(self._buf) < self.min_decisions:
            return
        B = np.asarray(self._buf)
        for ax in (0, 1):
            d, h = B[:, ax], B[:, 2 + ax]
            self.lost[ax] = bool(h.mean() < self.lost_rate)
            if h.sum() <= 1e-9:
                continue
            step = float((h * d).sum() / h.sum() - d.mean())
            self.c[ax] = float(np.clip(self.c[ax] + self.eta / self.window * step, -self.max_px, self.max_px))
        self.n_updates += 1

    def hit_rates(self) -> np.ndarray:
        if not self._buf:
            return np.ones(2)
        B = np.asarray(self._buf)
        return B[:, 2:].mean(axis=0)

    def context(self, scale_px: float) -> np.ndarray:
        """State features for SAC: fast offset / S and per-axis hit rate over the window (4 dims)."""
        hr = self.hit_rates()
        return np.array([self.c[0] / scale_px, self.c[1] / scale_px, hr[0], hr[1]], np.float32)
