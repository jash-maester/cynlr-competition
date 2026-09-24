"""Timing estimation for the classical controllers (plans/03 "Delay estimator", re/SPEC.md §5/§8).

Everything here is computed from what a real client can see: packet arrival times, the (stale) green in the
packets, bytes 8-15 (``|g - b|`` or the blue position) and its own command log.  Three pieces:

* :class:`SnapshotClock` — the green in a packet is a *snapshot* refreshed every R ≈ 30-40 ms, one snapshot
  behind (SPEC §5).  Distinct values in the packet stream mark the refresh instants; the value that appears at
  client time ``t_c`` was drawn by the UI loop about ``R̂ + tick/2`` earlier.  So every distinct snapshot is a
  position sample with an explicit, estimated timestamp ``t_meas = t_c − R̂ − tick/2`` (client clock minus the
  one-way network delay, which cancels against the same term in the delay round trip below).
* :class:`DelayEstimator` — bytes 8-15 identify which of our recent commands the blue currently shows
  (``b ∈ {g ± f8} × {g ± f9}``; commands are dithered ±1 px when identical so the match is unique).  The first
  packet showing command k bounds its apply time, giving a round-trip sample ``d_k`` (send → apply → report);
  ``d̂`` = sliding-window median, spread = 1.4826·MAD.  A command sent at ``t_s`` is therefore applied at
  ``t_s + d̂`` on the same "client minus one-way" clock as ``t_meas``.
* :class:`SmithWrapper` — turns any position predictor (``update(t, pos)`` / ``forecast(dt)``) into a forecast
  at the time the command will be scored: ``t_target = t_s + d̂ + aim_frac·tick``, so the horizon is
  ``H = t_target − t_meas_last = (t_s − t_c) + d̂ + R̂ + tick/2 + aim_frac·tick`` — explicit and estimated.
  The delay spread is folded in by forecasting at a few horizon quantiles (a Gaussian mixture), and
  :func:`choose_target` picks the integer command maximising the mixture's box probability (tolerance-aware:
  it differs from rounding the mean only when the spread is comparable to the box, which is exactly when it
  matters).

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
    one when the reported green changed (≥ ``min_isi_ms`` after the previous accepted change, faster changes
    are per-packet noise on the same snapshot), and one *repeat* sample when the value has not changed for
    more than ``static_factor·R̂`` (the green really stood still over a refresh: a genuine zero-motion
    measurement, which keeps the filter from extrapolating a stale velocity at path extremes).
    """

    def __init__(self, refresh_guess_ms: float = 36.0, tick_guess_ms: float = 5.5, min_isi_ms: float = 20.0,
                 window: int = 24, static_factor: float = 1.6, sample_offset_ticks: float = 0.5) -> None:
        self.refresh_guess = float(refresh_guess_ms)
        self.tick_guess = float(tick_guess_ms)
        self.min_isi = float(min_isi_ms)
        self.window = int(window)
        self.static_factor = float(static_factor)
        self.sample_offset_ticks = float(sample_offset_ticks)
        self.reset()

    def reset(self) -> None:
        self.value: tuple[int, int] | None = None
        self.t_change = 0.0          # client time of the last accepted change (bumped by R̂ on repeats)
        self.t_change_real = 0.0     # ... not bumped: used for the interval statistics
        self.intervals: deque[float] = deque(maxlen=self.window)
        self.refresh_ms = self.refresh_guess
        self.n_changes = 0
        self.n_repeats = 0
        self.n_packets = 0

    @property
    def sample_offset_ms(self) -> float:
        """Age of a snapshot's position at the time its value first appears at the client (R̂ + tick/2)."""
        return self.refresh_ms + self.sample_offset_ticks * self.tick_guess

    def observe(self, t_ms: float, gx: int, gy: int) -> list[tuple[float, tuple[int, int]]]:
        self.n_packets += 1
        v = (int(gx), int(gy))
        out: list[tuple[float, tuple[int, int]]] = []
        if self.value is None:
            self.value = v
            self.t_change = self.t_change_real = t_ms
            self.n_changes += 1
            return [(t_ms - self.sample_offset_ms, v)]
        if v != self.value:
            if t_ms - self.t_change_real >= self.min_isi:
                interval = t_ms - self.t_change_real
                k = max(1, int(round(interval / self.refresh_ms)))
                self.intervals.append(interval / k)
                if len(self.intervals) >= 3:
                    self.refresh_ms = float(np.median(self.intervals))
                self.value = v
                self.t_change = self.t_change_real = t_ms
                self.n_changes += 1
                out.append((t_ms - self.sample_offset_ms, v))
            return out
        # unchanged: a repeat sample once the value has outlived a whole refresh
        if t_ms - self.t_change > self.static_factor * self.refresh_ms:
            self.t_change += self.refresh_ms
            self.n_repeats += 1
            out.append((self.t_change - self.sample_offset_ms, v))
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

    Parameters: ``prior_ms`` is used until the first sample; ``window`` samples feed the median / MAD;
    ``dither`` makes a command that equals one of the last ``uniq_k`` commands unique (±1, ∓1, ±2 ... px on x)
    but only while a fresh delay sample is needed (none in the last ``dither_refresh_ms``), so the dither
    costs nothing once d̂ has converged; ``obs_mode`` is ``"abs_diff"`` or ``"blue_pos"``.
    """

    prior_ms: float = 4.0
    window: int = 24
    log_len: int = 64
    dither: bool = True
    uniq_k: int = 3
    dither_refresh_ms: float = 150.0
    obs_mode: str = "abs_diff"
    sigma_floor_ms: float = 1.0
    max_age_ms: float = 500.0
    log: deque = field(default_factory=deque, repr=False)
    samples: deque = field(default_factory=deque, repr=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.log = deque(maxlen=self.log_len)
        self.samples = deque(maxlen=self.window)
        self.seq_next = 0
        self.active_seq = -1
        self.t_prev_pkt = None
        self.t_last_sample = -1e18
        self.d_hat_ms = self.prior_ms
        self.d_sigma_ms = max(self.sigma_floor_ms, 2.0)
        self.n_samples = 0
        self.n_matched = 0
        self.n_unmatched = 0
        self.n_dithered = 0

    # -- commands -----------------------------------------------------------------------------------------
    def record_command(self, t_send_ms: float, x: int, y: int) -> tuple[int, int, int]:
        """Register a command about to be sent; returns ``(seq, x', y')`` with the dither applied."""
        x, y = int(x), int(y)
        if self.dither and self.log:
            need = self.n_samples == 0 or (t_send_ms - self.t_last_sample) > self.dither_refresh_ms
            if need:
                recent = {(c.x, c.y) for c in list(self.log)[-self.uniq_k:]}
                if (x, y) in recent:
                    for off in (1, -1, 2, -2, 3, -3):
                        if (x + off, y) not in recent:
                            x += off
                            break
                    self.n_dithered += 1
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
            hit = None
            for c in reversed(self.log):
                if c.t_send > t_ms:
                    continue
                if t_ms - c.t_send > self.max_age_ms:
                    break
                if (c.x, c.y) in cands:
                    hit = c
                    break
            if hit is None:
                self.n_unmatched += 1
            else:
                self.n_matched += 1
                if hit.seq > self.active_seq:
                    self.active_seq = hit.seq
                    lo = hit.t_send if self.t_prev_pkt is None else max(self.t_prev_pkt, hit.t_send)
                    d = 0.5 * (lo + t_ms) - hit.t_send
                    if d >= 0.0:
                        self.samples.append(d)
                        self.n_samples += 1
                        self.t_last_sample = t_ms
                        self._refresh()
                        new = True
        self.t_prev_pkt = t_ms
        return new

    def _refresh(self) -> None:
        s = np.fromiter(self.samples, float, len(self.samples))
        med = float(np.median(s))
        mad = float(np.median(np.abs(s - med))) * 1.4826 if s.size >= 3 else 2.0
        self.d_hat_ms = med
        self.d_sigma_ms = max(self.sigma_floor_ms, mad)

    def diagnostics(self) -> dict:
        return {"d_hat_ms": self.d_hat_ms, "d_sigma_ms": self.d_sigma_ms, "n_delay_samples": self.n_samples,
                "inflight": self.inflight, "n_unmatched": self.n_unmatched, "n_dithered": self.n_dithered}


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


def _box_prob(c: np.ndarray, mu: np.ndarray, sigma: np.ndarray, half: float) -> np.ndarray:
    """P(|X − c| < half) for X ~ N(mu, sigma²), broadcast."""
    return ndtr((c + half - mu) / sigma) - ndtr((c - half - mu) / sigma)


def choose_target(means: np.ndarray, sigmas: np.ndarray, weights: np.ndarray, two_t: float,
                  extra: np.ndarray | None = None) -> np.ndarray:
    """Integer green estimate ĝ maximising Σ_k w_k P_k(|ĝ_x − g_x| < 2T) P_k(|ĝ_y − g_y| < 2T).

    Candidates: the rounded component means, the rounded mixture mean, their ±1 px neighbours and ``extra``.
    Returns an int64 (2,) array.  With a single component this is plain rounding of the mean."""
    means = np.atleast_2d(np.asarray(means, float))
    sigmas = np.atleast_2d(np.asarray(sigmas, float))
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
    i, j = np.unravel_index(int(np.argmax(p)), p.shape)
    return np.array([cx[i], cy[j]], np.int64)


class SmithWrapper:
    """Forecast a predictor at the scoring time of the command about to be sent (module docstring)."""

    def __init__(self, predictor, delay: DelayEstimator, clock: SnapshotClock, tick_ms: float = 5.5,
                 aim_frac: float = 0.5, n_horizons: int = 8, sigma_floor: float = 0.5,
                 v_delay_sigma: bool = True) -> None:
        self.predictor = predictor
        self.delay = delay
        self.clock = clock
        self.tick_ms = float(tick_ms)
        self.aim_frac = float(aim_frac)
        self.n_horizons = max(1, int(n_horizons))
        self.sigma_floor = float(sigma_floor)
        self.v_delay_sigma = bool(v_delay_sigma)
        k = self.n_horizons
        self._z = ndtri((np.arange(k) + 0.5) / k) if k > 1 else np.zeros(1)
        self._w = np.full(k, 1.0 / k)

    def t_target(self, t_send_ms: float) -> float:
        return t_send_ms + self.delay.d_hat_ms + self.aim_frac * self.tick_ms

    def horizon_ms(self, t_send_ms: float) -> float:
        return self.t_target(t_send_ms) - self.predictor.t_last

    def forecast(self, t_send_ms: float) -> Forecast:
        t_tgt = self.t_target(t_send_ms)
        h0 = t_tgt - self.predictor.t_last
        sd = self.delay.d_sigma_ms
        K = self.n_horizons
        if K == 1 or sd <= 0.0:
            m, v = self.predictor.forecast(h0)
            sig = np.sqrt(np.maximum(v, 0.0) + self.sigma_floor**2)
            if self.v_delay_sigma and sd > 0:
                sig = np.sqrt(sig**2 + (self.predictor.v_hat * sd) ** 2)
            return Forecast(m[None, :], sig[None, :], np.ones(1), h0, t_tgt)
        means = np.empty((K, 2))
        sigmas = np.empty((K, 2))
        for i, z in enumerate(self._z):
            m, v = self.predictor.forecast(h0 + z * sd)
            means[i] = m
            sigmas[i] = np.sqrt(np.maximum(v, 0.0) + self.sigma_floor**2)
        return Forecast(means, sigmas, self._w, h0, t_tgt)

    def target(self, t_send_ms: float, two_t: float) -> tuple[np.ndarray, Forecast]:
        f = self.forecast(t_send_ms)
        return choose_target(f.means, f.sigmas, f.weights, two_t), f
