"""Timing estimation for the classical controllers (plans/03 "Delay estimator", re/SPEC.md §5/§8).

Everything here is computed from what a real client can see: packet arrival times, the (stale) green in the
packets, bytes 8-15 (``|g - b|`` or the blue position) and its own command log.  Three pieces:

* :class:`SnapshotClock` — the green in a packet is a *snapshot* refreshed every R ≈ 30-40 ms, one snapshot
  behind (SPEC §5).  Distinct values in the packet stream mark the refresh instants; the value that appears at
  client time ``t_c`` was drawn by the UI loop about ``R̂ + tick/2`` earlier.  So every distinct snapshot is a
  position sample with an explicit, estimated timestamp ``t_meas = t_c − R̂ − tick/2`` (client "arrival" clock).
  The very first value seen has an unknown age (its refresh instant was never observed) and any value outside
  the green clip box (the app's uninitialised ``(0, 0)`` snapshot) is not a green position: neither is a sample.
* :class:`DelayEstimator` — bytes 8-15 identify which of our recent commands the blue currently shows
  (``b ∈ {g ± f8} × {g ± f9}``).  A packet at ``t_k`` that is the first to show command ``c`` (sent at ``t_s``)
  bounds its apply time to ``(max(t_{k−1}, t_s), t_k]`` on the arrival clock, i.e. ``d = t_apply − t_s`` lies in
  ``(lo_k, hi_k]``.  Over a window the delay is estimated as the robust intersection of those intervals
  (``d̂`` = centre, spread = width/√12) when they are consistent — a constant delay is pinned down to a
  fraction of the packet period as soon as the send phase drifts relative to the packets (command clock) —
  and as the median / 1.4826·MAD of the interval midpoints otherwise (a varying delay: queueing, spikes).
  Commands that equal one of the last few are dithered ±1 px on x so the match is unique (only while a fresh
  sample is needed, and never when the tolerance box is narrower than the dither); an ambiguous match
  (several unmatched commands with the same value) is never used as a sample.
* :class:`SmithWrapper` — turns any position predictor (``update(t, pos)`` / ``forecast(dt)``) into a forecast
  at the times the command will be *scored*: it is applied at ``t_s + d`` and stays until the next command is
  applied, ``Δ_send`` later, so the scored instants are ``t_s + d + U(0, Δ_send)`` with ``d ~ N(d̂, σ_d²)``.
  The wrapper forecasts at ``K_d × K_u`` quantile horizons (a Gaussian mixture in position) and
  :func:`choose_target` picks the integer command maximising the mixture's box probability (tolerance-aware:
  it differs from rounding the mean only when the spread is comparable to the box, which is exactly when it
  matters).  The horizon is ``H = t_target − t_meas_last = (t_s − t_c) + d̂ + R̂ + tick/2 + Δ_send/2``.

Continuous-time models: :func:`transition` gives F(Δt) = exp(AΔt) for the integrator chain (position,
velocity, acceleration[, jerk]) and :func:`process_noise` the matching white-noise Q(Δt).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.special import ndtr, ndtri

__all__ = [
    "DelayEstimator", "Forecast", "SmithWrapper", "SnapshotClock", "choose_target", "process_noise",
    "transition",
]

SQRT12 = math.sqrt(12.0)
COORD_MAX = 1e7  # any forecast beyond this is a diverged predictor, not a position


# ------------------------------------------------------------------------------------------ CT models
def transition(n: int, dt: float) -> np.ndarray:
    """F(Δt) = exp(AΔt) for the n-state integrator chain [p, v, a, ...]: F_ij = Δt^(j−i)/(j−i)! for j ≥ i."""
    F = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            F[i, j] = dt ** (j - i) / math.factorial(j - i)
    return F


def process_noise(n: int, dt: float, q: float) -> np.ndarray:
    """Q(Δt) for white noise of intensity ``q`` driving the highest derivative of the n-state chain:
    Q_ij = q Δt^(2n−1−i−j) / ((n−1−i)! (n−1−j)! (2n−1−i−j))  (n = 3: the familiar Δt⁵/20, Δt⁴/8, Δt³/3 ...)."""
    Q = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            p = 2 * n - 1 - i - j
            Q[i, j] = q * dt ** p / (math.factorial(n - 1 - i) * math.factorial(n - 1 - j) * p)
    return Q


# ------------------------------------------------------------------------------------------ snapshot clock
class SnapshotClock:
    """Distinct-snapshot detector + refresh-period estimator (see the module docstring).

    ``observe(t_ms, gx, gy)`` returns the list of new position samples ``[(t_meas_ms, (gx, gy)), ...]``:
    one when the reported green changed by a *refresh* (≥ ``min_isi_ms`` after the previous accepted change and
    a jump beyond the noise gate), and one *repeat* sample when a timed value has not changed for more than
    ``static_factor·R̂`` (the green really stood still over a refresh: a genuine zero-motion measurement, which
    keeps the filter from extrapolating a stale velocity at path extremes).

    Per-packet noise on the reported green (``obs_noise_sigma`` in the harsh profile) makes the value change on
    almost every packet; a change within ``min_isi_ms`` of the last refresh cannot be a refresh and (if small)
    calibrates ``sigma_noise`` (RMS of those jumps), and a change is accepted as a refresh only if its jump
    exceeds ``1 + noise_k·sigma_noise`` px (with no noise every 1 px change counts).  ``valid_min`` is the green clip-box
    inset (SPEC §1): a reported coordinate below it is not a green.
    """

    def __init__(self, refresh_guess_ms: float = 36.0, tick_guess_ms: float = 5.5, min_isi_ms: float = 20.0,
                 window: int = 24, static_factor: float = 1.6, sample_offset_ticks: float = 0.5,
                 valid_min: int = 28, repeats: bool = True, noise_k: float = 3.0,
                 noise_ewma: float = 0.1, noise_cap_px: float = 4.0) -> None:
        self.refresh_guess = float(refresh_guess_ms)
        self.tick_guess = float(tick_guess_ms)
        self.min_isi = float(min_isi_ms)
        self.window = int(window)
        self.static_factor = float(static_factor)
        self.sample_offset_ticks = float(sample_offset_ticks)
        self.valid_min = int(valid_min)
        self.repeats = bool(repeats)
        self.noise_k = float(noise_k)
        self.noise_ewma = float(noise_ewma)
        self.noise_cap_px = float(noise_cap_px)
        self.reset()

    def reset(self) -> None:
        self.value: tuple[int, int] | None = None   # accepted snapshot value
        self.last_pkt: tuple[int, int] | None = None
        self.timed = False           # the current value's refresh instant was observed
        self.t_change = 0.0          # client time of the last accepted change (bumped by R̂ on repeats)
        self.t_change_real = 0.0     # ... not bumped: used for the interval statistics
        self.intervals: deque[float] = deque(maxlen=self.window)
        self.refresh_ms = self.refresh_guess
        self.sigma_noise = 0.0       # RMS per-packet noise on the reported green (px)
        self.n_changes = 0
        self.n_repeats = 0
        self.n_packets = 0
        self.n_invalid = 0
        self.n_noise = 0

    @property
    def sample_offset_ms(self) -> float:
        """Age of a snapshot's position at the time its value first appears at the client (R̂ + tick/2)."""
        return self.refresh_ms + self.sample_offset_ticks * self.tick_guess

    @property
    def noise_gate_px(self) -> float:
        return 1.0 + self.noise_k * self.sigma_noise

    def valid(self, gx: int, gy: int) -> bool:
        return int(gx) >= self.valid_min and int(gy) >= self.valid_min

    def _note_noise(self, v: tuple[int, int], jump: int, sure: bool) -> None:
        self.n_noise += 1
        # only a change too soon after a refresh is surely noise (a small later one may be slow motion), and
        # a large "too soon" jump (missed refresh, junction) is not noise either
        if sure and jump <= self.noise_cap_px:
            j2 = 0.5 * ((v[0] - self.value[0]) ** 2 + (v[1] - self.value[1]) ** 2)  # per-axis mean square
            self.sigma_noise = math.sqrt((1 - self.noise_ewma) * self.sigma_noise**2 + self.noise_ewma * j2)

    def observe(self, t_ms: float, gx: int, gy: int) -> list[tuple[float, tuple[int, int]]]:
        self.n_packets += 1
        v = (int(gx), int(gy))
        out: list[tuple[float, tuple[int, int]]] = []
        if not self.valid(gx, gy):
            self.n_invalid += 1
            return out
        if self.value is None:
            self.value = self.last_pkt = v
            self.timed = False
            self.t_change = self.t_change_real = t_ms
            return out
        if v != self.last_pkt:
            self.last_pkt = v
            since = t_ms - self.t_change_real
            jump = max(abs(v[0] - self.value[0]), abs(v[1] - self.value[1]))
            sure = self.timed and since < self.min_isi
            if sure or jump < self.noise_gate_px:
                self._note_noise(v, jump, sure)     # too soon after a refresh / within the noise: not a refresh
            else:
                if self.timed:
                    k = max(1, round(since / self.refresh_ms))
                    self.intervals.append(since / k)
                    if len(self.intervals) >= 3:
                        self.refresh_ms = float(np.median(self.intervals))
                self.value = v
                self.timed = True
                self.t_change = self.t_change_real = t_ms
                self.n_changes += 1
                out.append((t_ms - self.sample_offset_ms, v))
            return out
        # unchanged: a repeat sample once a timed value has outlived a whole refresh
        if self.repeats and self.timed and t_ms - self.t_change > self.static_factor * self.refresh_ms:
            self.t_change += self.refresh_ms
            self.n_repeats += 1
            out.append((self.t_change - self.sample_offset_ms, self.value))
        return out

    def snapshot_age_ms(self, t_ms: float) -> float:
        """Age of the newest snapshot's position at client time ``t_ms``."""
        return t_ms - self.t_change + self.sample_offset_ms


# ------------------------------------------------------------------------------------------ delay estimator
@dataclass
class _Cmd:
    seq: int
    t_send: float
    x: int
    y: int


@dataclass
class DelayEstimator:
    """Command → apply delay from bytes 8-15 (see the module docstring).

    Parameters: ``prior_ms`` / ``prior_sigma_ms`` are used until the first sample; ``window`` samples feed the
    interval intersection / median; ``dither`` makes a command that equals one of the last ``uniq_k`` commands
    unique (±1, ∓1, ±2 ... px on x) but only while a fresh delay sample is needed (none in the last
    ``dither_refresh_ms``) and only when ``dither_min_box`` ≤ the tolerance box (``set_box``); ``obs_mode`` is
    ``"abs_diff"`` or ``"blue_pos"``.  ``q_edge`` is the quantile used for the robust interval intersection
    (0.15: up to ~15 % of the bounds may be violated by delay outliers before the intersection collapses).
    ``stale_ms``: with no match for that long (the blue was moved by the app's idle event, or commands were
    lost) every command is assumed to have landed, so the in-flight count cannot dead-lock a sender.
    """

    prior_ms: float = 3.0
    prior_sigma_ms: float = 2.0
    window: int = 24
    log_len: int = 64
    dither: bool = True
    uniq_k: int = 3
    dither_refresh_ms: float = 150.0
    dither_min_box: float = 1.5
    obs_mode: str = "abs_diff"
    sigma_floor_ms: float = 0.5
    max_age_ms: float = 500.0
    stale_ms: float = 60.0
    q_edge: float = 0.15
    log: deque = field(default_factory=deque, repr=False)
    samples: deque = field(default_factory=deque, repr=False)

    def __post_init__(self) -> None:
        self.box_half = float("inf")
        self.reset()

    def reset(self) -> None:
        self.log = deque(maxlen=self.log_len)
        self.samples = deque(maxlen=self.window)   # (d_lo, d_hi) per matched command
        self.seq_next = 0
        self.active_seq = -1
        self.t_prev_pkt = None
        self.t_last_match = None
        self.n_stale = 0
        self.t_last_sample = -1e18
        self.d_hat_ms = self.prior_ms
        self.d_sigma_ms = max(self.sigma_floor_ms, self.prior_sigma_ms)
        self.consistent = False
        self.n_samples = 0
        self.n_matched = 0
        self.n_ambiguous = 0
        self.n_unmatched = 0
        self.n_dithered = 0
        self._ambiguous_recent = False
        self.t_last_send = None
        self.send_interval_ms = 0.0    # EWMA of the interval between record_command calls (0 = unknown)

    def set_box(self, two_t: float) -> None:
        """Tolerance half-width (2T px): the dither is disabled when it would leave the box."""
        self.box_half = float(two_t)

    # -- commands -----------------------------------------------------------------------------------------
    def record_command(self, t_send_ms: float, x: int, y: int) -> tuple[int, int, int]:
        """Register a command about to be sent; returns ``(seq, x', y')`` with the dither applied."""
        x, y = int(x), int(y)
        if self.dither and self.log and self.box_half >= self.dither_min_box:
            need = (self.n_samples == 0 or self._ambiguous_recent
                    or (t_send_ms - self.t_last_sample) > self.dither_refresh_ms)
            if need:
                recent = {(c.x, c.y) for c in list(self.log)[-self.uniq_k:]}
                if (x, y) in recent:
                    for off in (1, -1, 2, -2, 3, -3):
                        if (x + off, y) not in recent:
                            x += off
                            break
                    self.n_dithered += 1
        if self.t_last_send is not None:
            dt = float(t_send_ms) - self.t_last_send
            if 0.0 < dt < 200.0:
                self.send_interval_ms = dt if self.send_interval_ms <= 0 else 0.9 * self.send_interval_ms + 0.1 * dt
        self.t_last_send = float(t_send_ms)
        seq = self.seq_next
        self.seq_next += 1
        self.log.append(_Cmd(seq, float(t_send_ms), x, y))
        return seq, x, y

    @property
    def inflight(self) -> int:
        """Commands sent after the one currently shown (0 when everything has landed)."""
        return self.seq_next - 1 - self.active_seq if self.seq_next else 0

    # -- packets ------------------------------------------------------------------------------------------
    def observe(self, t_ms: float, gx: int, gy: int, f8: int, f9: int) -> bool:
        """One packet; returns True when a new delay sample was recorded."""
        new = False
        if self.log:
            if self.obs_mode == "blue_pos":
                cands = {(int(f8), int(f9))}
            else:
                xs = {int(gx) - int(f8), int(gx) + int(f8)}
                ys = {int(gy) - int(f9), int(gy) + int(f9)}
                cands = {(x, y) for x in xs for y in ys}
            hits: list[_Cmd] = []
            shown_old = False
            for c in reversed(self.log):
                if c.t_send > t_ms:
                    continue
                if t_ms - c.t_send > self.max_age_ms:
                    break
                if (c.x, c.y) in cands:
                    if c.seq <= self.active_seq:
                        shown_old = True
                        break
                    hits.append(c)
            if hits or shown_old:
                self.t_last_match = t_ms
            if hits:
                self.n_matched += 1
                if len(hits) == 1 and not shown_old:
                    hit = hits[0]
                    self.active_seq = hit.seq
                    lo = hit.t_send if self.t_prev_pkt is None else max(self.t_prev_pkt, hit.t_send)
                    d_lo, d_hi = lo - hit.t_send, t_ms - hit.t_send
                    if d_hi >= 0.0:
                        self.samples.append((max(d_lo, 0.0), d_hi))
                        self.n_samples += 1
                        self.t_last_sample = t_ms
                        self._ambiguous_recent = False
                        self._refresh()
                        new = True
                else:
                    # several (or an already shown and newer identical) commands fit: no delay information,
                    # but identical commands are as good as applied for the in-flight count
                    self.n_ambiguous += 1
                    self._ambiguous_recent = True
                    self.active_seq = hits[0].seq
            elif not shown_old:
                self.n_unmatched += 1
                t_ref = self.t_last_match if self.t_last_match is not None else self.log[0].t_send
                if t_ms - t_ref > self.stale_ms:
                    self.active_seq = self.seq_next - 1
                    self.t_last_match = t_ms
                    self.n_stale += 1
        self.t_prev_pkt = t_ms
        return new

    def _refresh(self) -> None:
        s = np.array(self.samples, float)  # (n, 2)
        n = s.shape[0]
        lo = float(np.quantile(s[:, 0], 1.0 - self.q_edge)) if n >= 3 else float(s[:, 0].max())
        hi = float(np.quantile(s[:, 1], self.q_edge)) if n >= 3 else float(s[:, 1].min())
        if hi > lo:
            self.consistent = True
            self.d_hat_ms = 0.5 * (lo + hi)
            self.d_sigma_ms = max(self.sigma_floor_ms, (hi - lo) / SQRT12)
        else:
            self.consistent = False
            mid = 0.5 * (s[:, 0] + s[:, 1])
            med = float(np.median(mid))
            mad = float(np.median(np.abs(mid - med))) * 1.4826 if n >= 3 else self.prior_sigma_ms
            width = float(np.median(s[:, 1] - s[:, 0])) / SQRT12
            self.d_hat_ms = med
            self.d_sigma_ms = max(self.sigma_floor_ms, math.hypot(mad, width))

    def diagnostics(self) -> dict:
        return {"d_hat_ms": self.d_hat_ms, "d_sigma_ms": self.d_sigma_ms, "n_delay_samples": self.n_samples,
                "d_consistent": float(self.consistent), "inflight": self.inflight,
                "n_unmatched": self.n_unmatched, "n_ambiguous": self.n_ambiguous, "n_dithered": self.n_dithered,
                "n_stale": self.n_stale,
                "send_interval_ms": self.send_interval_ms}


# ------------------------------------------------------------------------------------------ Smith wrapper
@dataclass
class Forecast:
    means: np.ndarray    # (K, 2) forecast green top-left per horizon component
    sigmas: np.ndarray   # (K, 2)
    weights: np.ndarray  # (K,)
    horizon_ms: float    # central horizon (t_target − t_meas_last)
    t_target_ms: float

    @property
    def mean(self) -> np.ndarray:
        return self.weights @ self.means

    @property
    def sigma(self) -> np.ndarray:
        """Per-axis std of the mixture (within + between components)."""
        m = self.mean
        return np.sqrt(self.weights @ (self.sigmas**2 + (self.means - m) ** 2))


def _box_prob(c: np.ndarray, mu: np.ndarray, sigma: np.ndarray, half: float) -> np.ndarray:
    """P(|X − c| < half) for X ~ N(mu, sigma²), broadcast."""
    return ndtr((c + half - mu) / sigma) - ndtr((c - half - mu) / sigma)


def choose_target(means: np.ndarray, sigmas: np.ndarray, weights: np.ndarray, two_t: float,
                  extra: np.ndarray | None = None) -> np.ndarray:
    """Integer green estimate ĝ maximising Σ_k w_k P_k(|ĝ_x − g_x| < 2T) P_k(|ĝ_y − g_y| < 2T).

    Candidates: the rounded component means, the rounded mixture mean, their ±1 px neighbours and ``extra``.
    Returns an int64 (2,) array.  With a single component this is plain rounding of the mean."""
    means = np.clip(np.nan_to_num(np.atleast_2d(np.asarray(means, float)), nan=0.0), -COORD_MAX, COORD_MAX)
    sigmas = np.clip(np.nan_to_num(np.atleast_2d(np.asarray(sigmas, float)), nan=COORD_MAX), 1e-6, COORD_MAX)
    weights = np.asarray(weights, float)
    mix = weights @ means
    if means.shape[0] == 1:
        return np.rint(mix).astype(np.int64)
    cx = np.unique(np.concatenate([np.rint(means[:, 0]), [np.rint(mix[0])]]))
    cy = np.unique(np.concatenate([np.rint(means[:, 1]), [np.rint(mix[1])]]))
    if extra is not None:
        cx = np.union1d(cx, np.rint(extra[..., 0]).ravel())
        cy = np.union1d(cy, np.rint(extra[..., 1]).ravel())
    cx = np.unique(np.concatenate([cx - 1, cx, cx + 1]))
    cy = np.unique(np.concatenate([cy - 1, cy, cy + 1]))
    half = float(two_t)
    px = _box_prob(cx[:, None], means[None, :, 0], sigmas[None, :, 0], half)  # (nx, K)
    py = _box_prob(cy[:, None], means[None, :, 1], sigmas[None, :, 1], half)  # (ny, K)
    p = np.einsum("ik,jk,k->ij", px, py, weights)
    # tie-break (wide boxes: many candidates are equally safe) toward the mixture mean
    p = p - 1e-9 * ((cx[:, None] - mix[0]) ** 2 + (cy[None, :] - mix[1]) ** 2)
    i, j = np.unravel_index(int(np.argmax(p)), p.shape)
    return np.array([cx[i], cy[j]], np.int64)


class SmithWrapper:
    """Forecast a predictor at the scoring times of the command about to be sent (module docstring).

    ``n_delay_q`` Gaussian quantiles of the delay × ``n_hold_q`` uniform quantiles of the hold window
    (``hold_ms``: fixed, or ``None`` = the estimator's running send interval, falling back to ``tick_ms``).
    ``v_delay_sigma`` folds the delay spread into the position std of a single-component forecast.
    """

    def __init__(self, predictor, delay: DelayEstimator, clock: SnapshotClock, tick_ms: float = 5.5,
                 n_delay_q: int = 4, n_hold_q: int = 4, sigma_floor: float = 0.5, hold_ms: float | None = None,
                 aim_frac: float = 0.5, v_delay_sigma: bool = True) -> None:
        self.predictor = predictor
        self.delay = delay
        self.clock = clock
        self.tick_ms = float(tick_ms)
        self.n_delay_q = max(1, int(n_delay_q))
        self.n_hold_q = max(1, int(n_hold_q))
        self.sigma_floor = float(sigma_floor)
        self.hold_ms = hold_ms
        self.aim_frac = float(aim_frac)
        self.v_delay_sigma = bool(v_delay_sigma)
        kd, ku = self.n_delay_q, self.n_hold_q
        zd = ndtri((np.arange(kd) + 0.5) / kd) if kd > 1 else np.zeros(1)
        uu = (np.arange(ku) + 0.5) / ku if ku > 1 else np.full(1, self.aim_frac)
        self._zd = np.repeat(zd, ku)          # (K,)
        self._u = np.tile(uu, kd)             # (K,)
        self.K = kd * ku
        self._w = np.full(self.K, 1.0 / self.K)

    def hold_window_ms(self) -> float:
        if self.hold_ms is not None:
            return float(self.hold_ms)
        h = self.delay.send_interval_ms
        return h if h > 0 else self.tick_ms

    def t_target(self, t_send_ms: float) -> float:
        """Central scoring time: apply + half the hold window."""
        return t_send_ms + self.delay.d_hat_ms + self.aim_frac * self.hold_window_ms()

    def horizon_ms(self, t_send_ms: float) -> float:
        return self.t_target(t_send_ms) - self.predictor.t_last

    def forecast(self, t_send_ms: float) -> Forecast:
        t_tgt = self.t_target(t_send_ms)
        h0 = t_tgt - self.predictor.t_last
        sd = self.delay.d_sigma_ms
        hold = self.hold_window_ms()
        if self.K == 1:
            m, v = self.predictor.forecast(h0)
            sig = np.sqrt(np.maximum(v, 0.0) + self.sigma_floor**2)
            if self.v_delay_sigma:
                s_t = math.hypot(sd, hold / SQRT12)
                sig = np.sqrt(sig**2 + (np.asarray(self.predictor.v_hat, float) * s_t) ** 2)
            return Forecast(m[None, :], sig[None, :], np.ones(1), h0, t_tgt)
        base = t_send_ms + self.delay.d_hat_ms - self.predictor.t_last
        hs = base + self._zd * sd + self._u * hold
        means = np.empty((self.K, 2))
        sigmas = np.empty((self.K, 2))
        for i, h in enumerate(hs):
            m, v = self.predictor.forecast(float(h))
            means[i] = m
            sigmas[i] = np.sqrt(np.maximum(v, 0.0) + self.sigma_floor**2)
        return Forecast(means, sigmas, self._w, h0, t_tgt)

    def target(self, t_send_ms: float, two_t: float) -> tuple[np.ndarray, Forecast]:
        f = self.forecast(t_send_ms)
        return choose_target(f.means, f.sigmas, f.weights, two_t), f
