"""Packet-stream estimators for the structure-exploiting ("spline") controller (plans/03 B6/S, re/SPEC.md §5/§8).

Everything here sees only what the real client sees: packet arrival times (client clock, ms), the stale green
snapshot in each packet, bytes 8–15 and the client's own command log.  The green in a packet is a *snapshot*
refreshed every R ≈ 36–45 ms and one snapshot behind, so a distinct value appears every R and was drawn by the
UI loop about R + T/2 earlier (T = UI tick).  Between two snapshots the green advanced an *integer* number of
ticks k ≈ R/T (7 or 8 at nominal timing), and the drawn position is a smooth function of the tick index, so the
tick index of every snapshot is identifiable from the positions alone — that is the key structural fact.

* :class:`SnapshotTracker` — distinct snapshots (value change ≥ ``min_isi_ms`` after the previous one) and the
  running refresh-interval estimate.
* :class:`PathFit` — local polynomial (degree 1–3, chosen by one-step hold-out error) of the current path in
  time (or tick) coordinates with a proper least-squares prediction variance; ``locate`` finds the coordinate
  that best explains a new sample (slips: stalls and the 1-tick joint pauses; junctions).
* :func:`solve_ticks` / :class:`TickClock` — the tick structure, as far as it is identifiable: smoothness in the
  tick index is invariant to affine changes of the index, so positions identify only the fractional part of
  R/T (the pattern of 7s and 8s); the base count needs an absolute reference — the junction period with the
  believed N (``SegmentCounter``).  The phase is read from the sawtooth residual of the time fit when v·T is
  large against the rounding noise.  The controller therefore works in *time* and treats ticks as a refinement.
* :class:`LatencyEstimator` — command → apply delay on the client clock from bytes 8–15: the first packet
  showing command k bounds its apply time to ``(t_prev_packet, t_packet]``; with varying send phases the
  intersection of the bounds over recent commands pins the delay to well under a packet period.  Identical
  commands are dithered ±1 px only while a fresh sample is needed.
* :class:`SegmentCounter` — N̂ (samples per segment) from the tick spacing of consecutive junctions
  (3N − 2 drawn ticks + end tick + 1–3 junction ticks per path).
* :func:`time_coverage` — the scoring times a command sent now will be active for (quantiles of its active
  window) and the apply-time std from the delay interval.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

__all__ = [
    "LatencyEstimator", "PathFit", "PhaseTracker", "SegmentCounter", "SnapshotTracker", "StructuralFit",
    "TickClock", "feasible_centre", "solve_ticks", "time_coverage",
]

US_PER_MS = 1000.0


# ------------------------------------------------------------------------------------------ snapshots
class SnapshotTracker:
    """Distinct green snapshots in the packet stream.

    ``observe(t_ms, gx, gy)`` returns ``(t_ms, (gx, gy))`` when the reported green differs from the last
    accepted snapshot and at least ``min_isi_ms`` have passed (faster changes are per-packet noise on the same
    snapshot), else ``None``.  Leading ``(0, 0)`` values (the app's uninitialised snapshot) are skipped.  The
    refresh interval R̂ is the median of the accepted intervals (multiples are divided out).
    """

    def __init__(self, refresh_guess_ms: float = 36.0, min_isi_ms: float = 28.0, window: int = 24) -> None:
        self.refresh_guess = float(refresh_guess_ms)
        self.min_isi = float(min_isi_ms)
        self.window = int(window)
        self.reset()

    def reset(self) -> None:
        self.value: tuple[int, int] | None = None
        self.t_last = 0.0
        self.intervals: deque[float] = deque(maxlen=self.window)
        self.refresh_ms = self.refresh_guess
        self.n_snapshots = 0
        self.n_packets = 0

    def observe(self, t_ms: float, gx: int, gy: int) -> tuple[float, tuple[int, int]] | None:
        self.n_packets += 1
        v = (int(gx), int(gy))
        if v == (0, 0) and self.value is None:
            return None
        if self.value is None:
            self.value, self.t_last = v, float(t_ms)
            self.n_snapshots += 1
            return float(t_ms), v
        if v == self.value or t_ms - self.t_last < self.min_isi:
            return None
        interval = float(t_ms) - self.t_last
        k = max(1, round(interval / self.refresh_ms))
        self.intervals.append(interval / k)
        if len(self.intervals) >= 3:
            self.refresh_ms = float(np.median(self.intervals))
        self.value, self.t_last = v, float(t_ms)
        self.n_snapshots += 1
        return float(t_ms), v


# ------------------------------------------------------------------------------------------ local path fit
def _basis(x: np.ndarray, deg: int) -> np.ndarray:
    return np.vander(np.asarray(x, float), deg + 1, increasing=True)


class PathFit:
    """Local polynomial of the current path in one coordinate (time or tick index; per axis, shared basis).

    The fit uses the last ``window`` samples; the degree (1–3) is the one with the smallest EWMA one-step
    hold-out error among those the sample count allows.  ``predict`` returns the mean and the least-squares
    prediction std ``σ·sqrt(1 + xᵀ(AᵀA)⁻¹x)`` (``σ`` floored at ``sigma_floor`` px: integer rounding).
    """

    def __init__(self, window: int = 14, sigma_floor: float = 0.3, max_degree: int = 3, ewma: float = 0.35,
                 min_for_degree: tuple[int, int, int] = (2, 4, 6)) -> None:
        self.window = int(window)
        self.sigma_floor = float(sigma_floor)
        self.max_degree = int(max_degree)
        self.ewma = float(ewma)
        self.min_for = min_for_degree
        self.reset()

    def reset(self) -> None:
        self.ns: list[int] = []
        self.gs: list[np.ndarray] = []
        self.deg = 0
        self.coef = np.zeros((1, 2))
        self.ata_inv = np.ones((1, 1))
        self.sigma = np.full(2, self.sigma_floor)
        self.x0 = 0.0
        self.xs = 1.0
        self.hold = {1: 4.0, 2: 3.0, 3: 3.0}

    @property
    def count(self) -> int:
        return len(self.ns)

    @property
    def n_last(self) -> int:
        return self.ns[-1] if self.ns else 0

    @property
    def g_last(self) -> np.ndarray:
        return self.gs[-1] if self.gs else np.zeros(2)

    def add(self, n: int, g) -> None:
        g = np.asarray(g, float)
        if self.count >= 2:  # hold-out score of every candidate degree at the new sample
            for d in (1, 2, 3):
                if d > self.max_degree or self.count < self.min_for[d - 1]:
                    continue
                mu = self._fit_predict(d, np.array([n], float))[0]
                err = float(np.abs(g - mu).max())
                self.hold[d] = (1 - self.ewma) * self.hold[d] + self.ewma * err
        self.ns.append(int(n))
        self.gs.append(g)
        self._refit()

    def _window(self) -> tuple[np.ndarray, np.ndarray]:
        k = min(self.window, self.count)
        return np.asarray(self.ns[-k:], float), np.asarray(self.gs[-k:], float)

    def _solve(self, d: int, n: np.ndarray, g: np.ndarray):
        x0 = n[-1]
        xs = max(1.0, 0.5 * (n[-1] - n[0]))
        A = _basis((n - x0) / xs, d)
        ata = A.T @ A
        try:
            ata_inv = np.linalg.inv(ata + 1e-9 * np.eye(d + 1))
        except np.linalg.LinAlgError:
            ata_inv = np.linalg.pinv(ata)
        coef = ata_inv @ (A.T @ g)
        r = g - A @ coef
        dof = max(len(n) - (d + 1), 1)
        sigma = np.sqrt((r * r).sum(axis=0) / dof)
        sigma = np.maximum(sigma, self.sigma_floor)
        if len(n) <= d + 1:
            sigma = np.maximum(sigma, 2.0 * self.sigma_floor)
        return coef, ata_inv, sigma, x0, xs

    def _fit_predict(self, d: int, n_query: np.ndarray) -> np.ndarray:
        n, g = self._window()
        d = min(d, len(n) - 1)
        coef, _inv, _s, x0, xs = self._solve(d, n, g)
        return _basis((n_query - x0) / xs, d) @ coef

    def _refit(self) -> None:
        n, g = self._window()
        allowed = [d for d in (1, 2, 3) if d <= self.max_degree and self.count >= self.min_for[d - 1]]
        if not allowed:
            self.deg = 0
            self.coef = np.array([g[-1]])
            self.ata_inv = np.ones((1, 1))
            self.sigma = np.full(2, 2.0 * self.sigma_floor)
            self.x0, self.xs = n[-1], 1.0
            return
        self.deg = min(allowed, key=lambda d: self.hold[d])
        self.coef, self.ata_inv, self.sigma, self.x0, self.xs = self._solve(self.deg, n, g)

    def predict(self, n_query) -> tuple[np.ndarray, np.ndarray]:
        """(mean (M, 2), std (M, 2)) at coordinates ``n_query``."""
        nq = np.atleast_1d(np.asarray(n_query, float))
        X = _basis((nq - self.x0) / self.xs, self.deg)
        mu = X @ self.coef
        lev = np.einsum("ij,jk,ik->i", X, self.ata_inv, X)
        sig = self.sigma[None, :] * np.sqrt(1.0 + np.maximum(lev, 0.0))[:, None]
        return mu, sig

    def v_hat(self) -> np.ndarray:
        """Velocity (px per coordinate unit) at the last sample."""
        if self.deg == 0:
            return np.zeros(2)
        return self.coef[1] / self.xs

    def locate(self, g, x_lo: float, x_hi: float, step: float = 1.0) -> tuple[float, float]:
        """Coordinate in [x_lo, x_hi] (grid ``step``) whose prediction is closest (max-abs) to ``g``:
        ``(x_best, resid_best)``."""
        grid = np.arange(float(x_lo), float(x_hi) + 1e-9, step)
        mu, _ = self.predict(grid)
        r = np.abs(mu - np.asarray(g, float)[None, :]).max(axis=1)
        i = int(np.argmin(r))
        return float(grid[i]), float(r[i])


# ------------------------------------------------------------------------------------------ tick clock
def _window_rss(n: np.ndarray, gs: np.ndarray, win: int, deg: int) -> np.ndarray:
    """Σ over sliding windows of ``win`` consecutive samples of the LS residual of a degree-``deg`` polynomial in
    ``n`` (C, L) through ``gs`` (L, 2) → (C,).  Local windows keep the model error below the assignment signal."""
    L = n.shape[1]
    W = L - win + 1
    idx = np.arange(win)[None, :] + np.arange(W)[:, None]  # (W, win)
    nw = n[:, idx]  # (C, W, win)
    gw = gs[idx]  # (W, win, 2)
    nm = nw.mean(axis=2, keepdims=True)
    ns = np.maximum(0.5 * (nw.max(axis=2, keepdims=True) - nw.min(axis=2, keepdims=True)), 1.0)
    x = (nw - nm) / ns
    A = np.stack([x**p for p in range(deg + 1)], axis=3)  # (C, W, win, p)
    ata = np.einsum("cwlp,cwlq->cwpq", A, A) + 1e-9 * np.eye(deg + 1)
    atg = np.einsum("cwlp,wld->cwpd", A, gw)
    coef = np.linalg.solve(ata, atg)
    res = gw[None] - np.einsum("cwlp,cwpd->cwld", A, coef)
    return np.einsum("cwld,cwld->c", res, res)


def solve_ticks(ts: np.ndarray, gs: np.ndarray, t_lo: float, t_hi: float, t_step: float = 0.02,
                n_phase: int = 16, win: int = 6, deg: int = 3, t_ref: float | None = None,
                tie_abs: float = 1.5, tie_rel: float = 0.25) -> tuple[float, float, np.ndarray, float]:
    """Grid search over (T, θ) of the tick assignment ``n_l = floor((t_l − θ)/T)`` minimising the summed
    local-window polynomial residual (:func:`_window_rss`).  Returns ``(T̂, θ̂, n (int), rss)`` with T̂/θ̂ at the
    centre of the feasible (T, θ) region of the winning assignment and ``n_0 = 0``.

    Smoothness is invariant to an affine change of the tick index, so positions identify only the fractional
    part of R/T (the pattern of 7s and 8s); ``t_ref`` (a prior on T or the junction-period estimate) picks the
    base count among near-tied assignments."""
    ts = np.asarray(ts, float)
    gs = np.asarray(gs, float)
    L = len(ts)
    if L < 4:
        raise ValueError("need at least 4 samples")
    win = min(win, L)
    deg = min(deg, win - 2)
    T = np.arange(t_lo, t_hi + 1e-9, t_step)
    phase = (np.arange(n_phase) + 0.5) / n_phase
    TT = np.repeat(T, n_phase)
    PH = np.tile(phase, len(T)) * TT  # φ ∈ [0, T): θ = t_0 − φ
    rel = ts[None, :] - ts[0]
    n = np.floor((rel + PH[:, None]) / TT[:, None])  # (C, L), n_0 = 0
    rss = _window_rss(n, gs, win, deg)
    dup = (np.diff(n, axis=1) < 1).any(axis=1)
    rss = np.where(dup, rss + 1e6, rss)
    best = int(np.argmin(rss))
    if t_ref is not None:
        tied = np.flatnonzero(rss <= rss[best] + max(tie_abs, tie_rel * rss[best]))
        best = int(tied[np.argmin(np.abs(TT[tied] - t_ref))])
    n_best = n[best].astype(int)
    T_hat, theta = feasible_centre(ts, n_best, t_lo, t_hi, min(t_step / 5, 0.005))
    return T_hat, theta, n_best, float(rss[best])


def feasible_centre(ts: np.ndarray, ns: np.ndarray, t_lo: float, t_hi: float,
                    step: float = 0.005) -> tuple[float, float]:
    """Centre of the (T, θ) region consistent with ``t_l ∈ [θ + n_l T, θ + (n_l + 1) T)``: T at the middle of the
    feasible T range (or at the least-violated T when the constraints contradict), θ at the middle of its
    interval there."""
    ts = np.asarray(ts, float)
    ns = np.asarray(ns, float)
    Tf = np.arange(t_lo, t_hi + 1e-9, step)
    hi = (ts[None, :] - ns[None, :] * Tf[:, None]).min(axis=1)
    lo = (ts[None, :] - (ns[None, :] + 1) * Tf[:, None]).max(axis=1)
    w = hi - lo
    feas = np.flatnonzero(w > 0)
    j = int(feas[feas.size // 2]) if feas.size else int(np.argmax(w))
    return float(Tf[j]), float(0.5 * (hi[j] + lo[j]))


class TickClock:
    """Tick period and phase, as far as they are identifiable.

    Smoothness of the path in the tick index is invariant to affine changes of the index, so the packet stream
    alone identifies T only up to the discrete family R/(k + f) (:func:`solve_ticks`); an absolute reference is
    needed.  ``period_from_junctions`` uses the junction period with the believed N: ``T = Δt / (3N − 2 + jx)``
    (drawn ticks + end tick + junction ticks).  The phase θ (time of the ticks modulo T in the sample frame) is
    estimated from the *sawtooth* residual of a smooth time fit: the drawn position lags the smooth curve by
    ``v·T·(frac((t − θ)/T) − ½)`` (:meth:`phase_from_residuals`); it needs v·T ≫ the rounding noise and is
    reported with its explained-variance fraction so callers can ignore it when it is not identifiable.
    """

    def __init__(self, tick_guess_ms: float = 5.5, t_range: tuple[float, float] = (5.0, 9.0)) -> None:
        self.T_guess = float(tick_guess_ms)
        self.t_lo, self.t_hi = float(t_range[0]), float(t_range[1])
        self.reset()

    def reset(self) -> None:
        self.T = self.T_guess
        self.theta = 0.0
        self.phase_quality = 0.0
        self.n_period_updates = 0

    def period_from_junctions(self, period_ms: float, n_seg: int, jx: float = 1.0) -> float:
        T = float(period_ms) / (3.0 * n_seg - 2.0 + jx)
        self.T = float(min(max(T, self.t_lo), self.t_hi))
        self.n_period_updates += 1
        return self.T

    def phase_from_residuals(self, ts: np.ndarray, res: np.ndarray, vs: np.ndarray, n_grid: int = 32) -> float:
        """θ ∈ [0, T) minimising Σ |res − (−v T (frac((t−θ)/T) − ½))|² over the samples; also sets
        ``phase_quality`` = 1 − RSS/TSS (≤ 0 when the sawtooth explains nothing)."""
        ts = np.asarray(ts, float)
        res = np.asarray(res, float)
        vs = np.asarray(vs, float)
        if len(ts) < 6:
            return self.theta
        thetas = np.arange(n_grid) * self.T / n_grid
        u = (ts[None, :] - thetas[:, None]) / self.T
        frac = u - np.floor(u)
        model = -vs[None, :, :] * self.T * (frac - 0.5)[:, :, None]  # (G, L, 2)
        rss = np.sum((res[None] - model) ** 2, axis=(1, 2))
        j = int(np.argmin(rss))
        tss = float(np.sum(res**2))
        self.theta = float(thetas[j])
        self.phase_quality = 1.0 - float(rss[j]) / max(tss, 1e-9)
        return self.theta

    def diagnostics(self) -> dict:
        return {"tick_ms_hat": self.T, "phase_hat_ms": self.theta, "phase_quality": self.phase_quality,
                "n_period_updates": self.n_period_updates}


# ------------------------------------------------------------------------------------------ latency
class LatencyEstimator:
    """Send → apply delay on the client clock (module docstring).  ``d_lo/d_hi`` = robust intersection of the
    per-command bounds over the last ``window`` matched commands, ``d_hat`` its midpoint (the median of the
    midpoints when the bounds contradict, e.g. under an RX backlog), ``d_sigma`` from the width."""

    def __init__(self, prior_ms: float = 3.0, window: int = 24, obs_mode: str = "abs_diff", dither: bool = True,
                 dither_refresh_ms: float = 150.0, max_age_ms: float = 400.0, sigma_floor_ms: float = 0.3,
                 quantile: float = 0.15) -> None:
        self.prior = float(prior_ms)
        self.window = int(window)
        self.obs_mode = obs_mode
        self.dither = bool(dither)
        self.dither_refresh = float(dither_refresh_ms)
        self.max_age = float(max_age_ms)
        self.sigma_floor = float(sigma_floor_ms)
        self.q = float(quantile)
        self.reset()

    def reset(self) -> None:
        self.log: deque[tuple[int, float, int, int]] = deque(maxlen=96)  # (seq, t_send, x, y)
        self.lower: deque[float] = deque(maxlen=self.window)
        self.upper: deque[float] = deque(maxlen=self.window)
        self.seq_next = 0
        self.active_seq = -1
        self.t_prev_pkt: float | None = None
        self.t_last_sample = -1e18
        self.d_lo = self.prior - 3.0
        self.d_hi = self.prior + 3.0
        self.d_hat = self.prior
        self.d_sigma = 2.0
        self.n_samples = 0
        self.n_unmatched = 0
        self.n_dithered = 0
        self._flip = 1

    def record_command(self, t_send_ms: float, x: int, y: int) -> tuple[int, int, int]:
        x, y = int(x), int(y)
        if self.dither and self.log and (t_send_ms - self.t_last_sample) > self.dither_refresh:
            recent = {(c[2], c[3]) for c in list(self.log)[-2:]}
            if (x, y) in recent:
                for off in (self._flip, -self._flip, 2 * self._flip):
                    if (x + off, y) not in recent:
                        x += off
                        break
                self._flip = -self._flip
                self.n_dithered += 1
        seq = self.seq_next
        self.seq_next += 1
        self.log.append((seq, float(t_send_ms), x, y))
        return seq, x, y

    @property
    def inflight(self) -> int:
        return (self.seq_next - 1 - self.active_seq) if self.seq_next else 0

    def observe(self, t_ms: float, gx: int, gy: int, f8: int, f9: int) -> bool:
        new = False
        if self.log:
            if self.obs_mode == "blue_pos":
                cands = {(int(f8), int(f9))}
            else:
                cands = {(int(gx) + sx * int(f8), int(gy) + sy * int(f9)) for sx in (-1, 1) for sy in (-1, 1)}
            hit = None
            for c in reversed(self.log):
                if c[1] > t_ms:
                    continue
                if t_ms - c[1] > self.max_age:
                    break
                if (c[2], c[3]) in cands:
                    hit = c
                    break
            if hit is None:
                self.n_unmatched += 1
            elif hit[0] > self.active_seq:
                self.active_seq = hit[0]
                lo = (self.t_prev_pkt if self.t_prev_pkt is not None else hit[1]) - hit[1]
                hi = t_ms - hit[1]
                if hi >= 0.0:
                    self.lower.append(max(lo, 0.0))
                    self.upper.append(hi)
                    self.n_samples += 1
                    self.t_last_sample = t_ms
                    self._refresh()
                    new = True
        self.t_prev_pkt = t_ms
        return new

    def _refresh(self) -> None:
        lo = np.fromiter(self.lower, float)
        hi = np.fromiter(self.upper, float)
        d_lo = float(np.quantile(lo, 1.0 - self.q))
        d_hi = float(np.quantile(hi, self.q))
        if d_lo < d_hi:
            self.d_lo, self.d_hi = d_lo, d_hi
            self.d_hat = 0.5 * (d_lo + d_hi)
        else:  # contradictory bounds (backlog / jitter): median of the midpoints, width from their spread
            mid = 0.5 * (lo + hi)
            self.d_hat = float(np.median(mid))
            spread = float(np.median(np.abs(mid - self.d_hat))) * 1.4826
            self.d_lo, self.d_hi = self.d_hat - spread, self.d_hat + spread
        self.d_sigma = max(self.sigma_floor, (self.d_hi - self.d_lo) / math.sqrt(12.0))

    def diagnostics(self) -> dict:
        return {"d_hat_ms": self.d_hat, "d_lo_ms": self.d_lo, "d_hi_ms": self.d_hi, "d_sigma_ms": self.d_sigma,
                "n_delay_samples": self.n_samples, "inflight": self.inflight, "n_unmatched": self.n_unmatched,
                "n_dithered": self.n_dithered}


# ------------------------------------------------------------------------------------------ N̂ / period
class SegmentCounter:
    """Junction period and N̂.  ``path_started(t_first)`` records the (estimated) time of a path's first tick;
    the period Δt (median of the intervals) gives, with the believed tick period, N̂ = round((Δt/T + 2 − jx)/3)
    (3N − 2 drawn ticks + end tick + jx junction ticks) and, with the believed N, T̂ = Δt/(3N − 2 + jx).  N and
    T are confounded (only their product is observed); ``prior`` (the Speed setting we believe) is used until a
    full path has been seen and to resolve the confounding."""

    def __init__(self, prior: int, tick_ms: float = 5.5, jx: float = 1.0, lo: int = 100, hi: int = 500) -> None:
        self.prior = int(prior)
        self.tick_ms = float(tick_ms)
        self.jx = float(jx)
        self.lo, self.hi = int(lo), int(hi)
        self.reset()

    def reset(self) -> None:
        self.periods: deque[float] = deque(maxlen=8)
        self.starts: list[float] = []
        self.n_hat = self.prior
        self.period_ms = (3.0 * self.prior - 2.0 + self.jx) * self.tick_ms

    def path_started(self, t_first: float) -> None:
        if self.starts:
            dt = float(t_first) - self.starts[-1]
            if 0.7 * self.period_ms < dt < 1.7 * self.period_ms:  # a missed junction would give ~2×
                self.periods.append(dt)
                self.period_ms = float(np.median(self.periods))
                est = round((self.period_ms / self.tick_ms + 2.0 - self.jx) / 3.0)
                self.n_hat = int(min(max(est, self.lo), self.hi))
        self.starts.append(float(t_first))

    @property
    def measured(self) -> bool:
        return len(self.periods) > 0

    def tick_ms_given_n(self, n_seg: int | None = None) -> float:
        n = self.prior if n_seg is None else int(n_seg)
        return self.period_ms / (3.0 * n - 2.0 + self.jx)

    def drawn_ms(self, tick_ms: float) -> float:
        """Duration from the first to the last drawn tick of a path: (3N − 3) ticks."""
        return self.period_ms - (2.0 + self.jx) * tick_ms


# ------------------------------------------------------------------------------------------ coverage
def time_coverage(t_send_ms: float, d_lo: float, d_hi: float, send_period_ms: float, n_points: int = 3,
                  d_sigma_ms: float = 0.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Scoring times a command sent at ``t_send_ms`` will be active for, as ``n_points`` equally weighted
    quantile times of the active window ``[t_send + d, t_send + d + P)`` (d at the middle of its interval) plus
    the std of the apply time (``(d_hi − d_lo)/√12`` ⊕ ``d_sigma_ms``) for the caller's forecast variance.
    Returns ``(times, weights, sigma_ms)``."""
    d_mid = 0.5 * (d_lo + d_hi)
    q = (np.arange(n_points) + 0.5) / n_points
    times = t_send_ms + d_mid + q * send_period_ms
    w = np.full(n_points, 1.0 / n_points)
    sig = math.sqrt((d_hi - d_lo) ** 2 / 12.0 + d_sigma_ms**2)
    return times, w, sig


# ------------------------------------------------------------------------------------------ phase tracker
class PhaseTracker:
    """UI-tick clock from *verified* (time, tick) pairs.

    A snapshot drawn at global tick ``g`` and first seen at curve time ``x`` (= t_vis − R̂) constrains the tick
    origin to ``t0 ∈ (x − (g+1)T, x − gT]``; the intersection over the last ``window`` pairs tracks the phase
    (tick jitter random-walks it by ~½ tick per 100 ticks at nominal timing).  An empty intersection means the
    ticks paused (a UI stall): the tracker re-anchors on the newest pair.  The period T̂ is the least-squares
    slope of x on g over the recent pairs once they span enough ticks; the ticks themselves come from the
    structural model, which identifies them unambiguously (residual 0.3 px vs v·T per tick).
    """

    def __init__(self, tick_guess_ms: float = 5.5, t_range: tuple[float, float] = (4.5, 10.0),
                 window: int = 8, period_window: int = 24, jitter_ms: float = 0.3, prior_pairs: int = 24) -> None:
        self.T_guess = float(tick_guess_ms)
        self.prior_pairs = int(prior_pairs)
        self.t_lo, self.t_hi = float(t_range[0]), float(t_range[1])
        self.window = int(window)
        self.period_window = int(period_window)
        self.jitter = float(jitter_ms)
        self.reset()

    def reset(self) -> None:
        self.T = self.T_guess
        self.lo = self.hi = None
        self.pairs: deque[tuple[float, int]] = deque(maxlen=max(self.period_window, self.window))
        self.raw: deque[tuple[float, int]] = deque(maxlen=self.period_window)
        self.pending: list[tuple[float, int]] = []
        self.n_slips = 0
        self.n_period_updates = 0

    @property
    def started(self) -> bool:
        return self.lo is not None

    @property
    def t0(self) -> float:
        return 0.5 * (self.lo + self.hi)

    @property
    def sigma_ms(self) -> float:
        return (self.hi - self.lo) / math.sqrt(12.0) + self.jitter

    def start(self, x: float) -> int:
        self.pairs.clear()
        self.raw.clear()
        self.pending.clear()
        self.pairs.append((float(x), 0))
        self.lo, self.hi = float(x) - self.T, float(x)
        return 0

    def predict(self, x) -> np.ndarray:
        """Continuous tick coordinate at curve times ``x`` (floor = the tick drawn then)."""
        return (np.asarray(x, float) - self.t0) / self.T

    def predict_int(self, x: float) -> int:
        return math.floor((float(x) - self.t0) / self.T)

    def time_of(self, g) -> np.ndarray | float:
        return self.t0 + np.asarray(g, float) * self.T

    def add(self, x: float, g: int) -> bool:
        """Record a *verified* pair (the tick identified unambiguously from the position, never from the timing
        prediction: that would be circular and pull the period towards R/k).  A pair that contradicts the
        current interval is held back; two mutually consistent contradicting pairs mean the ticks really
        paused (a UI stall) and the tracker re-anchors on them.  Returns False when the pair was held back or
        caused a re-anchor."""
        x, g = float(x), int(g)
        self.raw.append((x, g))  # every verified pair feeds the period (consistency needs the right period)
        T_old = self.T
        self._update_period()
        if abs(self.T - T_old) > 1e-9:  # the interval was computed with the old period: rebuild it
            recent = list(self.pairs)[-self.window:]
            self.lo, self.hi = recent[-1][0] - (recent[-1][1] + 1) * self.T, recent[-1][0] - recent[-1][1] * self.T
            for t, n in reversed(recent[:-1]):
                l2, h2 = max(self.lo, t - (n + 1) * self.T), min(self.hi, t - n * self.T)
                if l2 >= h2:
                    break
                self.lo, self.hi = l2, h2
        lo_new, hi_new = x - (g + 1) * self.T, x - g * self.T
        lo, hi = max(self.lo, lo_new), min(self.hi, hi_new)
        if lo < hi:
            self.pending.clear()
            self.pairs.append((x, g))
            recent = list(self.pairs)[-self.window:]
            lo = max(t - (n + 1) * self.T for t, n in recent)
            hi = min(t - n * self.T for t, n in recent)
            if lo < hi:
                self.lo, self.hi = lo, hi
            else:  # the window has drifted: keep the newest pairs that agree
                self.lo, self.hi = lo_new, hi_new
                for t, n in reversed(recent[:-1]):
                    l2, h2 = max(self.lo, t - (n + 1) * self.T), min(self.hi, t - n * self.T)
                    if l2 >= h2:
                        break
                    self.lo, self.hi = l2, h2
            return True
        self.pending.append((x, g))
        if len(self.pending) >= 2:
            (x1, g1), (x2, g2) = self.pending[-2], self.pending[-1]
            l2 = max(x1 - (g1 + 1) * self.T, x2 - (g2 + 1) * self.T)
            h2 = min(x1 - g1 * self.T, x2 - g2 * self.T)
            if l2 < h2:  # a consistent new phase: re-anchor
                self.n_slips += 1
                self.pairs.clear()
                self.pairs.append((x1, g1))
                self.pairs.append((x2, g2))
                self.pending.clear()
                self.lo, self.hi = l2, h2
        return False

    def _update_period(self) -> None:
        """Theil–Sen slope of x on g over the recent verified pairs (robust to a stall inside the window),
        shrunk towards the configured guess (right at nominal timing)."""
        pts = list(self.raw)
        if len(pts) < 8:
            return
        g = np.array([n for _t, n in pts], float)
        t = np.array([t for t, _n in pts])
        if g.max() - g.min() < 60:
            return
        dg = g[None, :] - g[:, None]
        dt = t[None, :] - t[:, None]
        ok = dg >= 20
        if not ok.any():
            return
        T = float(np.median(dt[ok] / dg[ok]))
        n = len(pts)
        T = (n * T + self.prior_pairs * self.T_guess) / (n + self.prior_pairs)
        self.T = min(max(T, self.t_lo), self.t_hi)
        self.n_period_updates += 1

    def diagnostics(self) -> dict:
        return {"tick_ms_hat": self.T, "phase_sigma_ms": self.sigma_ms if self.started else -1.0,
                "n_phase_slips": self.n_slips, "n_period_updates": self.n_period_updates}


# ------------------------------------------------------------------------------------------ structural fit
class StructuralFit:
    """Exact inversion of the app's path generator (re/SPEC.md §2, ``chase.sim.path``; plans/10 A7).

    The path is ``fit[1:]`` where ``fit`` is the least-squares cubic B-spline (10 control points, clamped uniform
    knots, centripetal parameters) through the 3 linear ramps of N points between the 4 seeds.  For a *given*
    parameterisation ``u`` (which depends only on the three segment lengths, i.e. two length ratios) the whole
    curve is **linear in the seeds**: ``ramp = M S``, ``c = (AᵀA)⁻¹Aᵀ M S``, ``g(u) = B(u) c``.  So the fit is
    a linear solve for the seeds (tight prior on seed 0 = the previous end point, weak prior on the others)
    inside a small grid search over the two ratios, plus an integer search over a common *shift* of the sample
    indices (the unknown first tick of the path).  Samples are given by integer path index (the app draws index
    1 at the first tick and 3N−2 at the last, ``chase/sim/NOTES_core.md``); the joints (the 1-tick pauses at
    indices N−2/N−1 and 2N−2/2N−1) and the end of the path come for free.

    ``ok`` is False (callers fall back to a local polynomial) when the residual rms exceeds ``max_rms`` px — the
    graceful degradation if the real app's knot placement differs from the replica.
    """

    def __init__(self, n_seg: int, pane_w: int, pane_h: int, inset: int = 28, degree: int = 3, n_ctrl: int = 10,
                 sigma_p0: float = 6.0, sigma_seed: float = 350.0, max_rms: float = 4.0, ratio_prior: float = 0.3,
                 rewiden_rms: float = 1.5) -> None:
        from scipy.interpolate import BSpline

        self._design = BSpline.design_matrix
        self.N = int(n_seg)
        self.pane = (int(pane_w), int(pane_h))
        self.inset = int(inset)
        self.degree = int(degree)
        self.n_ctrl = int(n_ctrl)
        self.sigma_p0 = float(sigma_p0)
        self.sigma_seed = float(sigma_seed)
        self.max_rms = float(max_rms)
        self.ratio_prior = float(ratio_prior)
        self.rewiden_rms = float(rewiden_rms)
        n_int = self.n_ctrl - self.degree - 1
        self.knots = np.concatenate([np.zeros(self.degree + 1), np.linspace(0.0, 1.0, n_int + 2)[1:-1],
                                     np.ones(self.degree + 1)])
        N = self.N
        self.M = np.zeros((3 * N, 4))  # ramp = M S: row i of segment j is (1−α) s_j + α s_{j+1}
        alpha = np.arange(N) / (N - 1)
        for j in range(3):
            self.M[j * N: (j + 1) * N, j] = 1.0 - alpha
            self.M[j * N: (j + 1) * N, j + 1] = alpha
        self.centre = np.array([pane_w / 2.0, pane_h / 2.0])
        self.reset()

    def reset(self) -> None:
        self.seeds = None
        self.ratios = None
        self.ratio_step = 0.2
        self.shift = 0
        self.P = None
        self.u = None
        self.c = None
        self.rms = float("inf")
        self.ok = False
        self.n_fits = 0

    @property
    def n_end(self) -> int:
        """Path index drawn at the last tick."""
        return 3 * self.N - 2

    # -- structure for given segment lengths ---------------------------------------------------------------
    def _structure(self, lengths: np.ndarray) -> None:
        N = self.N
        d = np.sqrt(np.maximum(lengths, 1e-9) / (N - 1))  # centripetal: sqrt of the chord per ramp step
        u = np.zeros(3 * N)
        steps = np.zeros(3 * N - 1)
        for j in range(3):
            steps[j * N: j * N + N - 1] = d[j]  # the joint step (index jN−1 → jN) stays 0
        np.cumsum(steps, out=u[1:])
        u /= u[-1]
        u[-1] = 1.0
        A = self._design(u, self.knots, self.degree).toarray()
        ata = A.T @ A + 1e-9 * np.eye(self.n_ctrl)
        self.P = np.linalg.solve(ata, A.T @ self.M)  # (n_ctrl, 4)
        self.u = u

    def _params_at(self, ns) -> np.ndarray:
        idx = np.clip(np.asarray(ns, float) + 1.0, 0.0, 3 * self.N - 1)  # ramp index = path index + 1
        return np.interp(idx, np.arange(3 * self.N), self.u)

    def _solve_seeds(self, ns, gs, p0, sigma_p0) -> tuple[np.ndarray, float]:
        Q = self._design(self._params_at(ns), self.knots, self.degree).toarray() @ self.P  # (L, 4)
        lam0, lam = 1.0 / sigma_p0, 1.0 / self.sigma_seed
        R = np.vstack([Q, lam0 * np.eye(4)[:1], lam * np.eye(4)[1:]])
        rhs = np.vstack([gs, lam0 * p0[None, :], lam * np.repeat(self.centre[None, :], 3, axis=0)])
        S = np.linalg.solve(R.T @ R + 1e-9 * np.eye(4), R.T @ rhs)
        res = gs - Q @ S
        return S, float(np.sqrt(np.mean(res**2)))

    @staticmethod
    def _ratios_to_lengths(r: np.ndarray) -> np.ndarray:
        """Log-ratios (log √L2/√L1, log √L3/√L1) → lengths with L1 = 1 (only the ratios matter for u)."""
        return np.array([1.0, np.exp(2.0 * r[0]), np.exp(2.0 * r[1])])

    @staticmethod
    def _lengths_to_ratios(lengths: np.ndarray) -> np.ndarray:
        L = np.maximum(np.asarray(lengths, float), 1e-6)
        return 0.5 * np.log(L[1:] / L[0])

    def fit(self, ns, gs, p0, sigma_p0: float | None = None, shifts=(0,), shift_prior: int | None = None,
            shift_prior_w: float = 0.3, shift_slack: int = 2) -> bool:
        """Fit the seeds (and the index shift) to samples ``(ns, gs)``; returns ``ok``.

        ``shifts``: integer offsets tried on all indices (the path's first tick is uncertain); the winner is
        stored in ``self.shift`` and the caller re-bases its indices.  ``shift_prior``: the shift at which the
        first tick would fall at the earliest plausible place (previous end + 2 ticks); up to ``shift_slack``
        ticks later (junction pause 1–3 ticks) is free, anything else is penalised quadratically."""
        ns = np.asarray(ns, float)
        gs = np.asarray(gs, float)
        p0 = np.asarray(p0, float)
        sig0 = self.sigma_p0 if sigma_p0 is None else float(sigma_p0)
        if self.ratios is None:
            self.ratios = np.zeros(2)
        step = self.ratio_step
        fine = step <= 0.06 and len(shifts) == 1
        if fine and self.rms > self.rewiden_rms:  # a stuck search shows as a high rms: re-widen
            step = 0.2
            fine = False

        def penalty(d: int, r: np.ndarray) -> float:
            pen = (1.0 + self.ratio_prior * float(r @ r)) * (1.0 + 0.03 * abs(d))
            if shift_prior is not None:
                e = shift_prior - d  # first tick later than the prior → e > 0
                e = -e if e < 0 else max(0.0, e - shift_slack)
                pen *= 1.0 + shift_prior_w * e * e
            return pen

        cands = [self.ratios.copy()]
        if fine:
            for k in range(2):
                for sgn in (-1.0, 1.0):
                    r = self.ratios.copy()
                    r[k] += sgn * step
                    cands.append(r)
        else:
            for d1 in (-1.0, 0.0, 1.0):  # 3 × 3 grid (a cross gets trapped in diagonal valleys at the joints)
                for d2 in (-1.0, 0.0, 1.0):
                    if d1 or d2:
                        cands.append(self.ratios + step * np.array([d1, d2]))
        if self.seeds is not None:
            cands.append(self._lengths_to_ratios(np.linalg.norm(np.diff(self.seeds, axis=0), axis=1)))
        best = None
        for ci, r in enumerate(cands):
            r = np.clip(r, -2.0, 2.0)
            self._structure(self._ratios_to_lengths(r))
            for d in shifts:
                S, rms = self._solve_seeds(ns + d, gs, p0, sig0)
                sc = rms * penalty(int(d), r)
                if best is None or sc < best[0]:
                    best = (sc, S, int(d), rms, r, ci)
        self.ratios = best[4]
        self.ratio_step = max(0.03, 0.7 * step) if best[5] == 0 else min(0.5, 1.5 * step)
        self.rms, self.seeds, self.shift = best[3], best[1], best[2]
        self._structure(self._ratios_to_lengths(self.ratios))
        self.c = self.P @ self.seeds
        self.ok = self.rms <= self.max_rms
        self.n_fits += 1
        return self.ok

    # -- queries ---------------------------------------------------------------------------------------------
    def predict_index(self, ns) -> np.ndarray:
        """Green (float, unclipped) at (fractional) path indices ``ns`` → (M, 2)."""
        ns = np.atleast_1d(np.asarray(ns, float))
        return self._design(self._params_at(ns), self.knots, self.degree).toarray() @ self.c

    def velocity_index(self, n: float) -> np.ndarray:
        """px per tick at path index ``n`` (central difference over the neighbouring ticks)."""
        p = self.predict_index([n - 1.0, n + 1.0])
        return 0.5 * (p[1] - p[0])

    def diagnostics(self) -> dict:
        return {"struct_ok": float(self.ok), "struct_rms": self.rms, "struct_fits": self.n_fits}
