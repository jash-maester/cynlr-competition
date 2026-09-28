"""Exploration schedule for the live actor: explore after a change, settle when the tracking is stable.

The executed SAC action is tanh(mu + k * sigma * eps). SAC still learns sigma (entropy target); this module only
scales how much of it the actor *executes*. SAC is off-policy, so the learner trains on whatever was sent.

    k(t) = k_min + (1 - k_min) * exp(-(t - t_change) / t_decay)

t_change is the last detected change: the hit rate over the last `short_s` seconds fell more than `rearm_drop`
below a slow baseline (EMA with time constant `baseline_tau_s`), at most once per `min_rearm_gap_s`. The run start
counts as a change.

The noise is also capped at `cap_frac` of the tolerance 2T, estimated online as the `tol_quantile` quantile of
|command error| over recent hit packets. It is clipped to [tol_min_px, tol_max_px] and falls back to `tol_fallback_px`
until enough hits are seen. At speed 500 the tolerance is 4 px, so an uncapped +-4 px noise alone would miss.
With `lost_rate` > 0 the estimate also falls back while the 2 s hit rate is below it: without hits the spread
estimate freezes at its last value (seen in the blind sweep: 15 px, too small to reach a 28 px size offset).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np


class ExploreSchedule:
    def __init__(self, t_decay_s: float = 30.0, k_min: float = 0.3, rearm_drop: float = 0.10, short_s: float = 2.0,
                 baseline_tau_s: float = 30.0, min_rearm_gap_s: float = 5.0, cap_frac: float = 0.1,
                 tol_quantile: float = 0.95, tol_window: int = 600, tol_min_px: float = 2.0,
                 tol_max_px: float = 60.0, tol_fallback_px: float = 37.6, min_short_packets: int = 40,
                 lost_rate: float = 0.0) -> None:
        self.t_decay_s = float(t_decay_s)
        self.k_min = float(k_min)
        self.rearm_drop = float(rearm_drop)
        self.short_s = float(short_s)
        self.baseline_tau_s = float(baseline_tau_s)
        self.min_rearm_gap_s = float(min_rearm_gap_s)
        self.cap_frac = float(cap_frac)
        self.tol_quantile = float(tol_quantile)
        self.tol_min_px, self.tol_max_px = float(tol_min_px), float(tol_max_px)
        self.tol_fallback_px = float(tol_fallback_px)
        self.min_short_packets = int(min_short_packets)
        self.lost_rate = float(lost_rate)  # > 0: while the short-window hit rate is below it, the estimate relaxes
        self._short: deque[tuple[float, bool]] = deque()
        self._errs: deque[float] = deque(maxlen=int(tol_window))
        self.baseline: float | None = None
        self._t_base: float | None = None
        self.t_change: float | None = None
        self.n_rearms = 0
        self.known_tol_px: float | None = None  # set when the app setting is known (informed sweeps)

    # -- packets --------------------------------------------------------------------------------------------
    def on_packet(self, t_s: float, hit: bool, err_px: tuple[float, float] | None) -> None:
        """One packet: its hit flag (both axes) and, when the displayed command is known, the per-axis error of
        the command against the lead-corrected target (for the tolerance estimate)."""
        if self.t_change is None:
            self.t_change = t_s
        self._short.append((t_s, bool(hit)))
        while self._short and t_s - self._short[0][0] > self.short_s:
            self._short.popleft()
        if hit and err_px is not None:
            self._errs.append(max(abs(err_px[0]), abs(err_px[1])))
        # slow baseline (EMA in time)
        if self._t_base is None:
            self.baseline, self._t_base = float(hit), t_s
        else:
            a = 1.0 - math.exp(-max(t_s - self._t_base, 0.0) / self.baseline_tau_s)
            self.baseline += a * (float(hit) - self.baseline)
            self._t_base = t_s
        # change detection
        if len(self._short) >= self.min_short_packets and self.baseline is not None:
            short = sum(h for _, h in self._short) / len(self._short)
            if short < self.baseline - self.rearm_drop and t_s - self.t_change >= self.min_rearm_gap_s:
                self.t_change = t_s
                self.n_rearms += 1

    # -- decisions ------------------------------------------------------------------------------------------
    def k(self, t_s: float) -> float:
        if self.t_change is None or self.t_decay_s <= 0:
            return 1.0
        return self.k_min + (1.0 - self.k_min) * math.exp(-max(t_s - self.t_change, 0.0) / self.t_decay_s)

    def tolerance_px(self) -> float:
        if self.known_tol_px is not None:
            return float(self.known_tol_px)
        if len(self._errs) < 50:
            return self.tol_fallback_px
        if self.lost_rate > 0 and len(self._short) >= self.min_short_packets and self.short_rate() < self.lost_rate:
            return self.tol_fallback_px  # hits vanished: the hit spread no longer measures the tolerance (blind)
        q = float(np.quantile(np.asarray(self._errs), self.tol_quantile))
        return float(np.clip(q, self.tol_min_px, self.tol_max_px))

    def max_noise_px(self) -> float:
        return self.cap_frac * self.tolerance_px()

    def short_rate(self) -> float:
        return sum(h for _, h in self._short) / len(self._short) if self._short else float("nan")
