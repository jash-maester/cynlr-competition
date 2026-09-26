"""Filter-based classical controllers B1–B5 (plans/03-classical-baselines.md) on the ``Controller`` protocol.

Every controller here is ``FilterController(predictor)``: a *predictor* estimates the green's motion from the
distinct snapshot samples (``delay.SnapshotClock``) and the controller wraps it with the delay estimator and
the Smith forecast (``delay.SmithWrapper``), adds the top-left offset ``Sg − Sb``, clips to the pane
estimate and dithers identical commands (``DelayEstimator.record_command``).

Predictors (all per axis, continuous time in ms, positions in px):

* :class:`LeadPredictor`      B1  finite-difference lead: p + v̂H (+ ½âH²) from the last 2–3 samples.
* :class:`PolyPredictor`      B2  least-squares polynomial (degree 2/3) over a sliding window, extrapolated.
* :class:`AlphaBetaGammaPredictor` B3  steady-state constant-acceleration filter with fixed gains.
* :class:`KalmanPredictor`    B4  Kalman filter, constant-acceleration (``model="ca"``) or constant-jerk
  (``"cj"``), continuous-time F(Δt)/Q(Δt) (``delay.transition`` / ``delay.process_noise``).
* :class:`IMMPredictor`       B5  interacting multiple models {CA, CJ, CA-high-noise} on a common 4-state.

A junction (new random path: position continuous, velocity not) is detected as an innovation beyond
``max(gate_px + gate_ms·|v̂|, gate_sigma·σ_pred)``; the predictor is restarted and, with ``restart="midpoint"``, seeded with a
synthetic sample at the old forecast's position half-way to the new sample, so the first post-junction
velocity is a coarse estimate instead of zero.

Predictor interface (duck-typed): ``reset(full=False)``, ``update(t_ms, pos)``, ``forecast(dt_ms) -> (mean(2,), var(2,))``,
attributes ``t_last``, ``n_samples``, ``p_hat`` (px, (2,)), ``v_hat`` (px/ms, (2,)).
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from chase.classical.base import BLUE_SIZE, ControllerConfig
from chase.classical.delay import DelayEstimator, SmithWrapper, SnapshotClock, process_noise, transition
from chase.sim import bounds

__all__ = [
    "AlphaBetaGammaController", "AlphaBetaGammaPredictor", "FilterController", "IMMController", "IMMPredictor",
    "KalmanController", "KalmanPredictor", "LeadController", "LeadPredictor", "PaneEstimate", "PolyController",
    "PolyPredictor", "load_scoring",
]

US_PER_MS = 1000.0
REPO = Path(__file__).resolve().parents[2]
_SCORING: dict | None = None


def load_scoring(path: str | Path | None = None) -> dict:
    """``configs/spec.yaml['scoring']`` (cached): the tolerance constants of re/SPEC.md §3."""
    global _SCORING
    if _SCORING is None or path is not None:
        import yaml

        with open(path or REPO / "configs" / "spec.yaml") as f:
            _SCORING = yaml.safe_load(f)["scoring"]
    return _SCORING


def _nominal_sample_ms() -> float:
    return 39.0  # 6 TX iterations of 6.5 ms ≥ the 36 ms refresh: the nominal distinct-snapshot interval


# ============================================================================================ predictors
class _InnovVar:
    """Innovation-based forecast variance for predictors without a covariance: an EWMA of the squared
    one-sample-ahead innovation, scaled by (H / Δt_sample)² (position error grows ~linearly with the horizon
    for a velocity error).  ``var_floor`` px².  The statistics describe the measurement noise, not the path,
    so a junction restart (``reset()``) keeps them; ``reset(full=True)`` (new episode) clears them."""

    INIT_VAR = 16.0

    def __init__(self, ewma: float = 0.3, var_floor: float = 0.25) -> None:
        self._ewma = float(ewma)
        self._var_floor = float(var_floor)
        self._innov_var = np.full(2, self.INIT_VAR)
        self._dt_ref = _nominal_sample_ms()

    def _innov_reset(self) -> None:
        self._innov_var = np.full(2, self.INIT_VAR)
        self._dt_ref = _nominal_sample_ms()

    def _innov_update(self, t_ms: float, z: np.ndarray) -> None:
        if self.n_samples >= 2:
            dt = t_ms - self.t_last
            m, _ = self.forecast(dt)
            e2 = (z - m) ** 2
            self._innov_var = (1 - self._ewma) * self._innov_var + self._ewma * e2
            self._dt_ref = (1 - self._ewma) * self._dt_ref + self._ewma * max(dt, 1.0)

    def _var(self, dt_ms: float) -> np.ndarray:
        ratio = max(dt_ms, 0.0) / max(self._dt_ref, 1.0)
        return np.maximum(self._innov_var * ratio * ratio, self._var_floor)


class LeadPredictor(_InnovVar):
    """B1: finite differences over the last ``order + 1`` samples (order 1: p + vH; order 2: + ½aH²)."""

    def __init__(self, order: int = 2, **kw) -> None:
        super().__init__(**kw)
        self.order = int(order)
        self.reset()

    def reset(self, full: bool = False) -> None:
        self.buf: deque[tuple[float, np.ndarray]] = deque(maxlen=3)
        self.t_last = 0.0
        self.n_samples = 0
        self.v_hat = np.zeros(2)
        self.a_hat = np.zeros(2)
        if full:
            self._innov_reset()

    def update(self, t_ms: float, pos) -> None:
        z = np.asarray(pos, float)
        self._innov_update(t_ms, z)
        self.buf.append((float(t_ms), z))
        self.t_last = float(t_ms)
        self.n_samples += 1
        n = len(self.buf)
        if n >= 2:
            (t0, p0), (t1, p1) = self.buf[-2], self.buf[-1]
            v1 = (p1 - p0) / max(t1 - t0, 1e-6)
            if n >= 3 and self.order >= 2:
                (tm, pm) = self.buf[-3]
                v0 = (p0 - pm) / max(t0 - tm, 1e-6)
                self.a_hat = (v1 - v0) / max(0.5 * (t1 - tm), 1e-6)
                self.v_hat = v1 + 0.5 * self.a_hat * (t1 - t0)  # velocity at t1 (v1 is the mid-interval value)
            else:
                self.a_hat = np.zeros(2)
                self.v_hat = v1
        else:
            self.v_hat = np.zeros(2)
            self.a_hat = np.zeros(2)

    @property
    def p_hat(self) -> np.ndarray:
        return self.buf[-1][1] if self.buf else np.zeros(2)

    def forecast(self, dt_ms: float) -> tuple[np.ndarray, np.ndarray]:
        m = self.p_hat + self.v_hat * dt_ms + 0.5 * self.a_hat * dt_ms * dt_ms
        return m, self._var(dt_ms)


class PolyPredictor(_InnovVar):
    """B2: least-squares polynomial of ``degree`` (2 or 3) over the last ``window`` samples, per axis."""

    def __init__(self, degree: int = 2, window: int = 6, **kw) -> None:
        super().__init__(**kw)
        self.degree = int(degree)
        self.window = int(window)
        self.reset()

    def reset(self, full: bool = False) -> None:
        self.buf: deque[tuple[float, np.ndarray]] = deque(maxlen=self.window)
        self.t_last = 0.0
        self.n_samples = 0
        self.v_hat = np.zeros(2)
        self.coef = np.zeros((1, 2))  # powers of τ = (t − t_last)/scale, ascending
        self.scale = 100.0
        if full:
            self._innov_reset()

    def update(self, t_ms: float, pos) -> None:
        z = np.asarray(pos, float)
        self._innov_update(t_ms, z)
        self.buf.append((float(t_ms), z))
        self.t_last = float(t_ms)
        self.n_samples += 1
        n = len(self.buf)
        deg = min(self.degree, n - 1)
        if deg <= 0:
            self.coef = z[None, :].copy()
            self.v_hat = np.zeros(2)
            return
        t = np.array([b[0] for b in self.buf])
        P = np.stack([b[1] for b in self.buf])
        tau = (t - self.t_last) / self.scale
        A = np.vander(tau, deg + 1, increasing=True)
        self.coef = np.linalg.lstsq(A, P, rcond=None)[0]
        self.v_hat = self.coef[1] / self.scale

    @property
    def p_hat(self) -> np.ndarray:
        return self.coef[0]

    def forecast(self, dt_ms: float) -> tuple[np.ndarray, np.ndarray]:
        tau = dt_ms / self.scale
        powers = tau ** np.arange(self.coef.shape[0])
        return powers @ self.coef, self._var(dt_ms)


class AlphaBetaGammaPredictor(_InnovVar):
    """B3: α-β-γ filter (steady-state CA Kalman with fixed gains) on a continuous-time predict step."""

    def __init__(self, alpha: float = 0.6, beta: float = 0.3, gamma: float = 0.05, **kw) -> None:
        super().__init__(**kw)
        self.alpha, self.beta, self.gamma = float(alpha), float(beta), float(gamma)
        self.reset()

    def reset(self, full: bool = False) -> None:
        self.x = np.zeros((3, 2))
        self.t_last = 0.0
        self.n_samples = 0
        if full:
            self._innov_reset()

    @property
    def v_hat(self) -> np.ndarray:
        return self.x[1]

    @property
    def p_hat(self) -> np.ndarray:
        return self.x[0]

    def update(self, t_ms: float, pos) -> None:
        z = np.asarray(pos, float)
        self._innov_update(t_ms, z)
        if self.n_samples == 0:
            self.x[0] = z
        elif self.n_samples == 1:
            dt = max(t_ms - self.t_last, 1e-6)
            self.x[1] = (z - self.x[0]) / dt
            self.x[0] = z
        else:
            dt = max(t_ms - self.t_last, 1e-6)
            xp = transition(3, dt) @ self.x
            r = z - xp[0]
            self.x[0] = xp[0] + self.alpha * r
            self.x[1] = xp[1] + self.beta / dt * r
            self.x[2] = xp[2] + 2.0 * self.gamma / (dt * dt) * r
        self.t_last = float(t_ms)
        self.n_samples += 1

    def forecast(self, dt_ms: float) -> tuple[np.ndarray, np.ndarray]:
        m = transition(3, dt_ms)[0] @ self.x
        return m, self._var(dt_ms)


def _q_from_px(n: int, q_px: float, dt0: float) -> float:
    """Process-noise intensity such that the position std grows by ``q_px`` over one nominal sample ``dt0``."""
    return q_px * q_px / process_noise(n, dt0, 1.0)[0, 0]


class KalmanPredictor:
    """B4: per-axis Kalman filter with a shared covariance (identical noise on x and y).

    ``model``: ``"ca"`` (3 states) or ``"cj"`` (4 states).  Process noise, one of: ``q_px`` = position std
    growth per nominal 39 ms sample (px; the interpretable form of the white-noise intensity) or ``q_rel`` =
    the same as a fraction of the current per-sample displacement ``|v̂|·39 ms`` (speed-adaptive: the right
    noise level scales with the green's speed, 6 px/tick at N = 100 vs 1.2 at N = 500; floor ``q_min_px``).
    ``r_px``: measurement std (rounding + snapshot noise); ``r_time_ms``: timing uncertainty of a sample, added
    as (v̂·r_time)².  ``p0``: initial std of the unobserved derivatives (px/ms, px/ms², ...) — large: two
    samples then fix v.
    """

    def __init__(self, model: str = "ca", q_px: float | None = None, q_rel: float | None = None,
                 r_px: float = 0.6, r_time_ms: float = 1.6, p0: float = 5.0, q_min_px: float = 0.3) -> None:
        if model not in ("ca", "cj"):
            raise ValueError("model must be 'ca' or 'cj'")
        if q_px is None:
            q_px = 1.0 if model == "ca" else 0.2  # the jerk state amplifies timing noise: CJ needs a smaller q
        self.model = model
        self.n = 3 if model == "ca" else 4
        self.dt0 = _nominal_sample_ms()
        self.q_px = float(q_px)
        self.q_rel = None if q_rel is None else float(q_rel)
        self.q_min_px = float(q_min_px)
        self.q = _q_from_px(self.n, self.q_px, self.dt0)
        self.r0 = float(r_px) ** 2
        self.r_time = float(r_time_ms)
        self.p0 = float(p0)
        self.reset()

    def reset(self, full: bool = False) -> None:
        n = self.n
        self.x = np.zeros((n, 2))
        self.P = np.diag([self.p0**2] + [self.p0**2] * (n - 1))
        self.t_last = 0.0
        self.n_samples = 0
        self.last_innov = np.zeros(2)
        self.last_S = 1.0

    @property
    def v_hat(self) -> np.ndarray:
        return self.x[1]

    @property
    def p_hat(self) -> np.ndarray:
        return self.x[0]

    def _q_now(self) -> float:
        if self.q_rel is None:
            return self.q
        disp = float(np.hypot(self.x[1, 0], self.x[1, 1])) * self.dt0
        return _q_from_px(self.n, max(self.q_rel * disp, self.q_min_px), self.dt0)

    def _r(self) -> float:
        v2 = float(self.x[1] @ self.x[1]) / 2.0  # mean per-axis v²
        return self.r0 + v2 * self.r_time * self.r_time

    def update(self, t_ms: float, pos) -> None:
        z = np.asarray(pos, float)
        n = self.n
        if self.n_samples == 0:
            self.x[0] = z
            self.P = np.diag([self.r0] + [self.p0**2] * (n - 1))
            self.t_last = float(t_ms)
            self.n_samples = 1
            return
        dt = max(t_ms - self.t_last, 1e-3)
        F = transition(n, dt)
        Q = process_noise(n, dt, self._q_now())
        x = F @ self.x
        P = F @ self.P @ F.T + Q
        r = self._r()
        S = P[0, 0] + r
        K = P[:, 0] / S
        y = z - x[0]
        self.x = x + np.outer(K, y)
        IKH = np.eye(n)
        IKH[:, 0] -= K
        self.P = IKH @ P @ IKH.T + np.outer(K, K) * r
        self.t_last = float(t_ms)
        self.n_samples += 1
        self.last_innov = y
        self.last_S = S

    def forecast(self, dt_ms: float) -> tuple[np.ndarray, np.ndarray]:
        n = self.n
        F = transition(n, dt_ms)
        m = F[0] @ self.x
        var = float(F[0] @ self.P @ F[0]) + process_noise(n, max(dt_ms, 0.0), self._q_now())[0, 0]
        return m, np.full(2, var)


class IMMPredictor:
    """B5: IMM over {CA, CJ, CA-high-noise} on a common 4-state [p, v, a, j] (CA models zero the jerk).

    ``q_px``: (q_ca, q_cj, q_high) position-std growth per nominal sample, or ``q_rel`` the same relative to the
    per-sample displacement (see :class:`KalmanPredictor`); ``p_stay``: Markov self-transition.
    The forecast is the moment-matched mixture; ``mode_probs`` exposes the mode weights.
    """

    def __init__(self, q_px=(1.0, 0.2, 8.0), q_rel=None, p_stay: float = 0.9, r_px: float = 0.6,
                 r_time_ms: float = 1.6, p0: float = 5.0, q_min_px: float = 0.3) -> None:
        self.q_px = tuple(float(q) for q in q_px)
        self.q_rel = None if q_rel is None else tuple(float(q) for q in q_rel)
        self.q_min_px = float(q_min_px)
        self.kinds = ("ca", "cj", "ca")
        self.M = len(self.kinds)
        self.p_stay = float(p_stay)
        self.r0 = float(r_px) ** 2
        self.r_time = float(r_time_ms)
        self.p0 = float(p0)
        self.dt0 = dt0 = _nominal_sample_ms()
        self.qs = [_q_from_px(3 if k == "ca" else 4, q, dt0) for k, q in zip(self.kinds, self.q_px)]
        off = (1.0 - self.p_stay) / (self.M - 1)
        self.Pi = np.full((self.M, self.M), off)
        np.fill_diagonal(self.Pi, self.p_stay)
        self.reset()

    def reset(self, full: bool = False) -> None:
        n = 4
        self.x = np.zeros((self.M, n, 2))
        self.P = np.stack([np.diag([self.p0**2] * n) for _ in range(self.M)])
        self.mu = np.full(self.M, 1.0 / self.M)
        self.t_last = 0.0
        self.n_samples = 0
        self.last_innov = np.zeros(2)
        self.last_S = 1.0

    @property
    def v_hat(self) -> np.ndarray:
        return self.mu @ self.x[:, 1]

    @property
    def p_hat(self) -> np.ndarray:
        return self.mu @ self.x[:, 0]

    @property
    def mode_probs(self) -> np.ndarray:
        return self.mu

    def _q_now(self, i: int) -> float:
        if self.q_rel is None:
            return self.qs[i]
        v = self.v_hat
        disp = float(np.hypot(v[0], v[1])) * self.dt0
        return _q_from_px(3 if self.kinds[i] == "ca" else 4, max(self.q_rel[i] * disp, self.q_min_px), self.dt0)

    def _fq(self, i: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
        q = self._q_now(i)
        if self.kinds[i] == "cj":
            return transition(4, dt), process_noise(4, dt, q)
        F = np.zeros((4, 4))
        F[:3, :3] = transition(3, dt)
        Q = np.zeros((4, 4))
        Q[:3, :3] = process_noise(3, dt, q)
        Q[3, 3] = 1e-12
        return F, Q

    def _r(self) -> float:
        v = self.v_hat
        return self.r0 + float(v @ v) / 2.0 * self.r_time * self.r_time

    def update(self, t_ms: float, pos) -> None:
        z = np.asarray(pos, float)
        if self.n_samples == 0:
            for i in range(self.M):
                self.x[i, 0] = z
                self.P[i] = np.diag([self.r0] + [self.p0**2] * 3)
            self.t_last = float(t_ms)
            self.n_samples = 1
            return
        dt = max(t_ms - self.t_last, 1e-3)
        M = self.M
        # mixing
        c = self.Pi.T @ self.mu                        # c_j = Σ_i Pi_ij mu_i
        mix = (self.Pi * self.mu[:, None]) / np.maximum(c[None, :], 1e-300)  # mix_ij = P(i | j)
        x0 = np.einsum("ij,ink->jnk", mix, self.x)     # (M, 4, 2)
        P0 = np.empty_like(self.P)
        for j in range(M):
            Pj = np.zeros((4, 4))
            for i in range(M):
                d = self.x[i] - x0[j]                  # (4, 2)
                Pj += mix[i, j] * (self.P[i] + (d @ d.T) / 2.0)
            P0[j] = Pj
        r = self._r()
        lik = np.empty(M)
        innov = np.zeros(2)
        S_mix = 0.0
        for j in range(M):
            F, Q = self._fq(j, dt)
            x = F @ x0[j]
            P = F @ P0[j] @ F.T + Q
            S = P[0, 0] + r
            K = P[:, 0] / S
            y = z - x[0]
            self.x[j] = x + np.outer(K, y)
            IKH = np.eye(4)
            IKH[:, 0] -= K
            self.P[j] = IKH @ P @ IKH.T + np.outer(K, K) * r
            lik[j] = np.exp(-0.5 * float(y @ y) / S) / (2 * np.pi * S)
            innov += self.mu[j] * y
            S_mix += self.mu[j] * S
        mu = c * lik
        s = mu.sum()
        self.mu = mu / s if s > 0 else np.full(M, 1.0 / M)
        self.t_last = float(t_ms)
        self.n_samples += 1
        self.last_innov = innov
        self.last_S = S_mix

    def forecast(self, dt_ms: float) -> tuple[np.ndarray, np.ndarray]:
        means = np.empty((self.M, 2))
        vars_ = np.empty(self.M)
        for j in range(self.M):
            F, Q = self._fq(j, max(dt_ms, 0.0))
            means[j] = F[0] @ self.x[j]
            vars_[j] = float(F[0] @ self.P[j] @ F[0]) + Q[0, 0]
        m = self.mu @ means
        spread = self.mu @ ((means - m) ** 2)
        v = float(self.mu @ vars_) + spread
        return m, v


# ============================================================================================ controller
class PaneEstimate:
    """Blue command clamp box from the pane guess and the running green extremes (SPEC §1: inset 28)."""

    INSET = 28

    def __init__(self, w_guess: int, h_guess: int, inset: int = INSET) -> None:
        self.inset = int(inset)
        self.lo = np.array([inset, inset], np.int64)
        self.hi = np.array([int(w_guess) - inset, int(h_guess) - inset], np.int64)
        self.gmax = np.array([0, 0], np.int64)

    def observe(self, gx: int, gy: int) -> None:
        if gx > self.gmax[0]:
            self.gmax[0] = gx
            self.hi[0] = max(self.hi[0], gx)
        if gy > self.gmax[1]:
            self.gmax[1] = gy
            self.hi[1] = max(self.hi[1], gy)

    def clip(self, xy: np.ndarray) -> np.ndarray:
        return np.minimum(np.maximum(xy, self.lo), self.hi)


class FilterController:
    """``Controller`` built from a predictor (see the module docstring).

    Knobs: ``n_delay_q`` × ``n_hold_q`` horizon-mixture components (1 × 1 = a point forecast at
    d̂ + hold/2), ``gate_px`` + ``gate_ms``·|v̂| / ``gate_sigma`` (junction detector: the innovation threshold
    is the max of the pixel gate, the timing-noise gate and gate_sigma·σ_pred), ``restart`` (``"midpoint"`` or
    ``"zero"``), ``dither``, ``delay_prior_ms``, ``sigma_floor`` (px, forecast std floor), ``repeats``
    (zero-motion samples from unchanged snapshots), ``hold_ms`` (fixed hold window; None = measured),
    ``min_gate_samples`` (no junction test until this many samples since the last restart).
    """

    def __init__(self, predictor, name: str = "filter", n_delay_q: int = 4, n_hold_q: int = 4,
                 gate_px: float = 6.0, gate_ms: float = 6.0, gate_sigma: float = 3.0, restart: str = "midpoint",
                 dither: bool = True, delay_prior_ms: float = 3.0, sigma_floor: float = 0.5,
                 min_isi_ms: float = 20.0, repeats: bool = True, hold_ms: float | None = None,
                 aim_frac: float = 0.5, v_delay_sigma: bool = True, min_gate_samples: int = 3) -> None:
        self.predictor = predictor
        self.name = name
        self.n_delay_q = int(n_delay_q)
        self.n_hold_q = int(n_hold_q)
        self.gate_px = float(gate_px)
        self.gate_ms = float(gate_ms)
        self.gate_sigma = float(gate_sigma)
        self.restart = restart
        self.dither = bool(dither)
        self.delay_prior_ms = float(delay_prior_ms)
        self.sigma_floor = float(sigma_floor)
        self.min_isi_ms = float(min_isi_ms)
        self.repeats = bool(repeats)
        self.hold_ms = hold_ms
        self.aim_frac = float(aim_frac)
        self.v_delay_sigma = bool(v_delay_sigma)
        self.min_gate_samples = max(2, int(min_gate_samples))
        self.cfg: ControllerConfig | None = None
        self.reset(ControllerConfig(speed=200, size=50.0))

    # -- protocol -----------------------------------------------------------------------------------------
    def reset(self, cfg: ControllerConfig) -> None:
        self.cfg = cfg
        self.sg = int(cfg.sg)
        self.offset = self.sg - BLUE_SIZE
        self.two_t = 2.0 * float(bounds.tolerance(cfg.speed, cfg.size, load_scoring()))
        self.tick_ms = float(cfg.tick_ms_guess)
        self.clock = SnapshotClock(cfg.snapshot_ms_guess, cfg.tick_ms_guess, self.min_isi_ms,
                                   valid_min=PaneEstimate.INSET, repeats=self.repeats)
        self.delay = DelayEstimator(prior_ms=self.delay_prior_ms, dither=self.dither, obs_mode=cfg.obs_mode)
        self.delay.set_box(self.two_t)
        self.pane = PaneEstimate(cfg.pane_w_guess, cfg.pane_h_guess)
        self.predictor.reset(full=True)
        self.smith = SmithWrapper(self.predictor, self.delay, self.clock, self.tick_ms, self.n_delay_q,
                                  self.n_hold_q, self.sigma_floor, self.hold_ms, self.aim_frac,
                                  self.v_delay_sigma)
        self.green = np.zeros(2, np.int64)
        self.n_packets = 0
        self.n_junctions = 0
        self.n_diverged = 0
        self.n_commands = 0
        self.last_junction_t = -1e18
        self.last = {"horizon_ms": 0.0, "pred_x": 0.0, "pred_y": 0.0, "sigma_x": 0.0, "sigma_y": 0.0,
                     "base_x": 0, "base_y": 0, "cmd_x": 0, "cmd_y": 0, "seq": -1}

    def observe(self, t_us: int, gx: int, gy: int, f8: int, f9: int, ex: bool, ey: bool) -> None:
        t_ms = t_us / US_PER_MS
        self.n_packets += 1
        if self.clock.valid(gx, gy):
            self.green[0], self.green[1] = int(gx), int(gy)
            self.pane.observe(int(gx), int(gy))
        self.delay.observe(t_ms, gx, gy, f8, f9)
        for t_meas, pos in self.clock.observe(t_ms, gx, gy):
            self._ingest(t_meas, np.asarray(pos, float))

    def _ingest(self, t_meas: float, z: np.ndarray) -> None:
        p = self.predictor
        if p.n_samples >= self.min_gate_samples:
            dt = t_meas - p.t_last
            m, var = p.forecast(dt)
            sig = np.sqrt(np.maximum(var, 0.0) + self.sigma_floor**2)
            v = np.asarray(p.v_hat, float)
            thr = np.maximum(self.gate_px + self.gate_ms * np.abs(v), self.gate_sigma * sig)
            if np.any(np.abs(z - m) > thr):
                self.n_junctions += 1
                self.last_junction_t = t_meas
                if self.restart == "midpoint" and dt > 1.0:
                    # the old motion continued to the (unknown) junction instant, assumed half-way: seed the
                    # restarted predictor with a constant-velocity point there
                    t_mid = p.t_last + 0.5 * dt
                    p_mid = np.asarray(p.p_hat, float) + v * (0.5 * dt)
                    p.reset()
                    p.update(t_mid, p_mid)
                else:
                    p.reset()
        p.update(t_meas, z)

    def command(self, t_us: int) -> tuple[int, int]:
        t_ms = t_us / US_PER_MS
        if self.predictor.n_samples == 0:
            base = self.green.astype(np.int64)
            fc_mean = base.astype(float)
            sig = np.zeros(2)
            horizon = 0.0
        else:
            base, fc = self.smith.target(t_ms, self.two_t)
            fc_mean = fc.mean
            horizon = fc.horizon_ms
            if np.all(np.isfinite(fc_mean)) and np.all(np.abs(fc_mean) < 1e6):
                sig = fc.sigma
            else:  # diverged predictor: restart it and echo the latest green
                self.n_diverged += 1
                self.predictor.reset()
                base = self.green.astype(np.int64)
                fc_mean = base.astype(float)
                sig = np.zeros(2)
        cmd = self.pane.clip(base + self.offset)
        reach = getattr(self, "reach", None)  # live: the app's learned command range (chase/live/reach.py)
        if reach is not None:
            cmd = np.asarray(reach.clip(int(cmd[0]), int(cmd[1])), dtype=np.int64)
        seq, x, y = self.delay.record_command(t_ms, int(cmd[0]), int(cmd[1]))
        self.n_commands += 1
        self.last = {"horizon_ms": float(horizon), "pred_x": float(fc_mean[0]), "pred_y": float(fc_mean[1]),
                     "sigma_x": float(sig[0]), "sigma_y": float(sig[1]), "base_x": int(base[0]),
                     "base_y": int(base[1]), "cmd_x": int(x), "cmd_y": int(y), "seq": int(seq)}
        return int(x), int(y)

    def diagnostics(self) -> dict:
        v = np.asarray(self.predictor.v_hat, float)
        d = dict(self.last)
        d.update(self.delay.diagnostics())
        d.update({"v_hat_x": float(v[0]), "v_hat_y": float(v[1]), "refresh_ms_hat": self.clock.refresh_ms,
                  "n_snapshots": self.clock.n_changes, "n_repeats": self.clock.n_repeats,
                  "sigma_noise_hat": self.clock.sigma_noise, "n_noise_changes": self.clock.n_noise,
                  "n_pred_samples": int(self.predictor.n_samples), "n_junctions": self.n_junctions,
                  "junction_age_ms": float(self.predictor.t_last - self.last_junction_t)
                  if self.n_junctions else 1e6,
                  "n_diverged": self.n_diverged, "n_packets": self.n_packets, "two_t": self.two_t, "sg": self.sg})
        return d


# ============================================================================================ named controllers
def _split(kw: dict, keys: tuple[str, ...]) -> tuple[dict, dict]:
    a = {k: v for k, v in kw.items() if k in keys}
    b = {k: v for k, v in kw.items() if k not in keys}
    return a, b


_PRED_LEAD = ("order", "ewma", "var_floor")
_PRED_POLY = ("degree", "window", "ewma", "var_floor")
_PRED_ABG = ("alpha", "beta", "gamma", "ewma", "var_floor")
_PRED_KF = ("model", "q_px", "q_rel", "r_px", "r_time_ms", "p0", "q_min_px")
_PRED_IMM = ("q_px", "q_rel", "p_stay", "r_px", "r_time_ms", "p0", "q_min_px")


class LeadController(FilterController):
    def __init__(self, **kw) -> None:
        pk, ck = _split(kw, _PRED_LEAD)
        super().__init__(LeadPredictor(**pk), name="lead", **ck)


class PolyController(FilterController):
    def __init__(self, **kw) -> None:
        pk, ck = _split(kw, _PRED_POLY)
        super().__init__(PolyPredictor(**pk), name="poly", **ck)


class AlphaBetaGammaController(FilterController):
    def __init__(self, **kw) -> None:
        pk, ck = _split(kw, _PRED_ABG)
        super().__init__(AlphaBetaGammaPredictor(**pk), name="abg", **ck)


class KalmanController(FilterController):
    def __init__(self, model: str = "ca", **kw) -> None:
        pk, ck = _split(kw, _PRED_KF)
        super().__init__(KalmanPredictor(model=model, **pk), name=f"kalman_{model}", **ck)


class IMMController(FilterController):
    def __init__(self, **kw) -> None:
        pk, ck = _split(kw, _PRED_IMM)
        super().__init__(IMMPredictor(**pk), name="imm", **ck)
