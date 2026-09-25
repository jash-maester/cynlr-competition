"""``jpf`` — lead + a deployable junction particle filter (reports/active_sensing.md, made client-side).

``lead`` runs everywhere except a window around every path junction, where the study's particle filter
(:mod:`chase.analysis.particles`) chooses the command that maximises the posterior P(inside) given the stale
snapshots **and the fresh flags of our own commands** (the study's ``greedy``).  The study was given the
junction tick, the previous end point p0, N and the exact (tick, blue) of every flag; here every one of those is
an estimate computed from packets only:

* **Snapshot display times.**  A distinct snapshot first seen at client time ``t_c(j)`` was captured by the TX
  loop at the *previous* refresh, whose own first packet arrived at ``t_c(j−1)`` (SPEC §5: the packet carries the
  snapshot before the current one).  So the green in it was on screen at ``τ = t_c(j−1) − ν̂`` (exact up to the
  one-way delay ν̂ and packet loss; ``t_c − R̂`` when the previous refresh was not seen).
* **Junction clock** (:class:`JunctionClock`).  A path lasts ``(3N − 2 + jx)`` UI ticks from tick 0 to the next
  path's tick 0.  The start-to-start period ``P̂`` is the median of the measured spacings of the posterior
  junction times, ``T̂ = P̂ / (3N̂ − 1)``, ``N̂`` = the believed Speed unless the spacing is inconsistent with any
  tick period in [4.5, 10] ms.  The prediction error of every junction (posterior t0 − predicted t0) is tracked
  and gives the prior spread ``σ_t`` of the next one (UI jitter random-walks the phase by ~0.3 ms·√ticks, and
  stalls only ever delay a junction, hence a late tail in the prior).
* **Old path / p0** (:class:`TrackFit`).  A polynomial in display time through the last ~6 snapshots of the old
  path; the old path is assumed to continue on it until its last drawn tick ``t_end = t0 − (1 + jx)·T̂`` and
  ``p0 = fit(t_end + T̂/2)`` (the phase-averaged fit through staircase samples is the drawn green half a tick
  later).
* **Particles** carry (new-path seeds, their own junction time ``t0_s``, a p0 offset ``δ_s``): the prior is a
  mixture of N(t̂0, σ_t) (80 %), an early uniform component and a late (stall) component, and
  ``p0_s = fit(t_end_s + T/2) + δ_s``; each particle's new path is ``H(f)·[p0_s, s1, s2, s3]`` (the bank is
  drawn once with a provisional p0 and shifted with ``H[..., 0]``, which ignores the change of the
  centripetal fractions — ≈ 15–20 % of the shift; the bank is redrawn when the prior p0 moves > 25 px).  Each
  particle has its own tick grid ``t0_s + iT̂``; before ``t_end_s`` it shows the old-path fit, then p0_s, then
  its new path.  A snapshot is a Gaussian kernel on the particle's green at τ; so the posterior over ``t0_s`` is
  the junction-time estimate and the posterior over ``δ_s`` the p0 estimate.
* **Flags.**  A packet's flags score the green of the last UI tick before its TX time ``t − ν̂`` against the
  blue active at *that tick*.  Bytes 8–15 (``DelayEstimator``) identify the command shown at TX time; it was
  applied at ``≈ t_send + d̂`` (clipped to the interval its acknowledgement allows).  For every particle the
  scored tick is on its own grid (during the end/junction pause the flags still belong to the last drawn tick),
  and the blue is the shown command if that tick is after its apply time, else the previous command.  A packet
  whose (tick, blue) under the posterior-mean grid equals the previous one is not used twice.  Approximations:
  ν̂ fixed (0.1 ms), one command change per tick at most, jitter inside the window ignored (absorbed by the
  smoothed likelihood, σ_k ≥ 1 px, lapse ε).
* **Window.**  Entered at ``t_end − margin_sigma·σ_t − margin_ticks·T̂`` (the particle bank is built in chunks
  over the preceding commands); left at 40 ticks after the posterior t0, or earlier once ≥ ``exit_snaps``
  new-path snapshots were used, the posterior sd is below ``exit_sd`` px and lead agrees with the filter.
  A junction that lead detects outside a window (the cold-start path, a mispredicted junction) opens a
  *fallback* window with a uniform t0 prior between the last two snapshots; a window whose snapshots keep
  following the old path after every particle has switched is restarted later (late junction).

``oracle_timing=True`` (registry ``jpf_oracle_timing``) replaces the junction clock and p0 by the twin's truth
(``ORACLE``, set by the evaluation harness): the gap to ``jpf`` is the cost of estimating them.
"""
from __future__ import annotations

import math
import time
from collections import deque

import numpy as np
from scipy.special import ndtr

from chase.analysis.particles import SplineTable, _argmax_centre, inside_limit

__all__ = ["ORACLE", "JunctionClock", "JunctionPFController", "TrackFit", "best_target", "get_table", "set_oracle"]

US_PER_MS = 1000.0
_TABLES: dict[tuple[int, int], SplineTable] = {}
ORACLE: list = [None]  # [source] with .junction_info(t_ms) -> dict (evaluation only; see set_oracle)


def set_oracle(src) -> None:
    """Install the ground-truth timing source used by ``oracle_timing=True`` (evaluation harness only).

    ``src.junction_info(t_ms)`` returns ``{pid, ticks, t0_cur, next_pid, t0_next, p0_next, T, jx}``: the current
    path id, ticks drawn in it, the time of its first tick, the next junction's path id, the time of its first
    tick extrapolated from the scheduled tick (future jitter unknown), its start point and the true tick period /
    pause."""
    ORACLE[0] = src


def get_table(n: int, K: int = 48) -> SplineTable:
    """Process-wide cache of the fast path replica per (N, K) (0.5–2.4 s to build once)."""
    key = (int(n), int(K))
    if key not in _TABLES:
        _TABLES[key] = SplineTable(int(n), K=int(K), grid=128)
    return _TABLES[key]


# ============================================================================================ estimators
class TrackFit:
    """Polynomial (per axis) of the displayed green in display time τ through the last ``n`` snapshots."""

    def __init__(self, n: int = 6, deg: int = 1, maxlen: int = 24) -> None:
        self.n, self.deg = int(n), int(deg)
        self.buf: deque[tuple[float, np.ndarray]] = deque(maxlen=maxlen)

    def add(self, tau: float, g) -> None:
        self.buf.append((float(tau), np.asarray(g, float)))

    def keep_after(self, t: float) -> None:
        self.buf = deque([b for b in self.buf if b[0] > t], maxlen=self.buf.maxlen)

    def __len__(self) -> int:
        return len(self.buf)

    def coef(self, drop_last: int = 0) -> tuple[float, float, np.ndarray, float] | None:
        """(t_ref, scale, C (d+1, 2), rms residual) or None without samples."""
        b = list(self.buf)[:len(self.buf) - drop_last] if drop_last else list(self.buf)
        b = b[-self.n:]
        if not b:
            return None
        t = np.array([x[0] for x in b])
        g = np.stack([x[1] for x in b])
        t_ref = float(t[-1])
        if len(b) == 1:
            return t_ref, 1.0, g[-1:].copy(), 1.0
        scale = max(float(t[-1] - t[0]), 1.0)
        d = min(self.deg, len(b) - 1)
        A = np.vander((t - t_ref) / scale, d + 1, increasing=True)
        C, *_ = np.linalg.lstsq(A, g, rcond=None)
        r = g - A @ C
        rms = float(np.sqrt(np.mean(r * r))) if len(b) > d + 1 else 1.0
        return t_ref, scale, C, rms

    @staticmethod
    def evaluate(fc, t) -> np.ndarray:
        """Fit ``fc`` (from :meth:`coef`) at times ``t`` (scalar or (S,)) → (S, 2)."""
        t_ref, scale, C, _ = fc
        x = (np.atleast_1d(np.asarray(t, float)) - t_ref) / scale
        out = np.repeat(C[0][None, :], x.size, axis=0)
        p = np.ones_like(x)
        for k in range(1, C.shape[0]):
            p = p * x
            out = out + p[:, None] * C[k][None, :]
        return out


class JunctionClock:
    """Start-to-start period P̂, T̂, N̂ and the junction-time prediction with its tracked error (module doc).

    Every window reports an *anchor* (its posterior t0).  Before P̂ is known, anchors are candidates: P̂ is
    accepted when two candidate spacings agree to ``agree`` (relative) with a tick period in ``t_range``, or one
    spacing agrees with the believed-Speed prior (3N − 2 + jx)·T_guess.  Afterwards an anchor is accepted only
    if it lies within max(0.15 P̂, 6σ) of the prediction (a window on a lead false alarm or a lost junction is
    junk and ignored); accepted anchors update P̂ (median of the recent spacings) and the error record."""

    def __init__(self, n_seg: int, tick_ms: float = 5.5, jx: float = 1.0, t_range=(4.5, 10.0),
                 jitter_ms: float = 0.35, stall_ms: float = 15.0, n0: float = 2.0, window: int = 8,
                 agree: float = 0.02) -> None:
        self.N_believed = int(n_seg)
        self.T_guess = float(tick_ms)
        self.jx = float(jx)
        self.t_lo, self.t_hi = float(t_range[0]), float(t_range[1])
        self.jitter_ms = float(jitter_ms)
        self.stall_ms = float(stall_ms)
        self.n0 = float(n0)
        self.window = int(window)
        self.agree = float(agree)
        self.reset()

    def reset(self) -> None:
        self.anchor: tuple[float, float] | None = None  # (t0, sd) of the last accepted junction
        self.cands: list[float] = []
        self.periods: deque[float] = deque(maxlen=self.window)
        self.errs: deque[float] = deque(maxlen=self.window)
        self.offset_ms = 0.0  # pending shift of the next prediction (a late junction)
        self.N = self.N_believed
        self.n_rejected = 0

    def ticks_per_path(self, n: int | None = None) -> float:
        return 3.0 * (self.N if n is None else n) - 2.0 + self.jx

    @property
    def measured(self) -> bool:
        return len(self.periods) > 0

    @property
    def P(self) -> float:
        if self.periods:
            return float(np.median(self.periods))
        return self.ticks_per_path() * self.T_guess

    @property
    def T(self) -> float:
        return float(min(max(self.P / self.ticks_per_path(), self.t_lo), self.t_hi))

    def sigma0(self) -> float:
        """Prior spread of a prediction: the phase random walk (≈ 0.35 ms·√ticks) ⊕ ~15 ms of UI stalls per path
        (nominal: 0.1 %/tick of 10–40 ms; the measured start-to-start periods vary by ±18 ms at N = 200)."""
        return max(1.5 * self.T, math.hypot(self.jitter_ms * math.sqrt(self.ticks_per_path()), self.stall_ms))

    def sigma(self) -> float:
        e = np.asarray(self.errs, float)
        return math.sqrt((self.n0 * self.sigma0() ** 2 + float(np.sum(e * e))) / (self.n0 + e.size))

    def _period_ok(self, dt: float) -> bool:
        return self.t_lo <= dt / self.ticks_per_path() <= self.t_hi

    def add_start(self, t0: float, sd: float = 0.0, predicted: float | None = None) -> bool:
        """Report a junction anchor; returns True when it was accepted."""
        t0 = float(t0)
        if not self.measured:
            self.cands.append(t0)
            self.cands = self.cands[-6:]
            c = self.cands
            sp = [(c[i + 1] - c[i], i + 1) for i in range(len(c) - 1) if self._period_ok(c[i + 1] - c[i])]
            P0 = self.ticks_per_path() * self.T_guess
            best = None
            for dt, j in sp:
                if abs(dt - P0) < self.agree * 1.25 * P0:
                    best = (dt, j)
            for (d1, j1) in sp:
                for (d2, j2) in sp:
                    if j2 > j1 and abs(d1 - d2) < self.agree * d2:
                        best = (0.5 * (d1 + d2), j2)
            if best is None:
                return False
            self.periods.append(best[0])
            self.anchor = (c[best[1]], float(sd))
            for later in c[best[1] + 1:]:
                self.add_start(later, sd)
            self.cands = []
            self.offset_ms = 0.0
            return True
        p = self.predict(t0 - 0.5 * self.P)
        ref = predicted if predicted is not None else (p[0] if p is not None else None)
        sig = self.sigma()
        lost = self.lost(t0)
        cap = 4.0 * self.sigma0() + 60.0
        if ref is not None and not lost and abs(t0 - ref) > max(0.15 * self.P, 6.0 * sig):
            self.n_rejected += 1
            if predicted is not None:  # a confirmed junction far from its prediction: the clock is unreliable
                self.errs.append(float(np.clip(t0 - ref, -cap, cap)))
            return False
        if self.anchor is not None:
            dt = t0 - self.anchor[0]
            k = max(1, round(dt / self.P))
            if abs(dt / k - self.P) < 0.1 * self.P:
                self.periods.append(dt / k)
        if ref is not None and not lost:
            self.errs.append(float(np.clip(t0 - ref, -cap, cap)))
        self.anchor = (t0, float(sd))
        self.offset_ms = 0.0
        return True

    def plausible(self, t0: float) -> bool:
        """Could a junction be at ``t0``?  Measured: within max(4σ, 10 T̂) of the prediction; before that: a
        spacing of 1 or 2 paths from the last candidate with a tick period in ``t_range`` (or no candidate yet)."""
        if self.measured:
            if self.lost(t0):
                return True
            p = self.predict(t0 - 0.5 * self.P)
            return p is None or abs(t0 - p[0]) < max(4.0 * p[1], 10.0 * self.T)
        if not self.cands:
            return True
        dt = t0 - self.cands[-1]
        return any(self._period_ok(dt / k) for k in (1, 2))

    def lost(self, t: float) -> bool:
        """No accepted anchor for more than 1.3 periods: a junction went unanchored (harsh stalls, a window that
        never saw the new path) — the next plausible anchor is accepted without the prediction gate."""
        return self.anchor is not None and t - self.anchor[0] > 1.3 * self.P

    def predict(self, t_now: float) -> tuple[float, float] | None:
        """(t0 of the next path, σ) on the client clock, or None before a period was measured."""
        if not self.measured or self.anchor is None:
            return None
        t0, sd = self.anchor
        P = self.P
        k = 1
        while t0 + k * P + self.offset_ms < t_now - 0.5 * P and k < 1000:
            k += 1  # a junction was missed entirely: extrapolate
        sig = math.sqrt(k * self.sigma() ** 2 + sd * sd)
        return t0 + k * P + self.offset_ms, sig


# ============================================================================================ bank / window
class _Bank:
    """Chunked prior bank: S seed triplets, their first K greens for the provisional start ``p0_build`` and the
    start-point weights ``h0`` (S, K) of the replica, so ``pts(p0) = pts + h0 (p0 − p0_build)``."""

    def __init__(self, table: SplineTable, S: int, p0_build, pane_w: int, pane_h: int, rng, inset: int = 28,
                 chunk: int = 256) -> None:
        self.table, self.S, self.K = table, int(S), table.K
        self.p0_build = np.asarray(p0_build, float)
        span = np.array([pane_w - 2 * inset, pane_h - 2 * inset], float)
        self.seeds = np.empty((self.S, 4, 2))
        self.seeds[:, 0] = self.p0_build
        self.seeds[:, 1:] = np.rint(rng.random((self.S, 3, 2)) * span + inset)
        self.pts = np.empty((self.S, self.K, 2))
        self.h0 = np.empty((self.S, self.K))
        self.chunk = int(chunk)
        self.pos = 0

    @property
    def done(self) -> bool:
        return self.pos >= self.S

    def step(self, n_chunks: int = 1) -> None:
        for _ in range(n_chunks):
            if self.done:
                return
            a, b = self.pos, min(self.pos + self.chunk, self.S)
            h = self.table.weights(self.seeds[a:b])
            self.pts[a:b] = np.einsum("skc,scd->skd", h, self.seeds[a:b])
            self.h0[a:b] = h[..., 0]
            self.pos = b

    def finish(self) -> None:
        while not self.done:
            self.step(64)
        if not hasattr(self, "a"):
            self.a = self.pts - self.h0[:, :, None] * self.p0_build[None, None, :]  # green = a + h0·p0


class _Window:
    """The junction posterior (module doc), Rao-Blackwellised over the end point p0.

    Particle s = (bank row ``bidx_s``, junction time ``t0_s``) with log weight; given the particle, every green is
    affine in p0 — ``g(t) = a_s(t) + b_s(t)·p0`` — so p0 | s is kept exactly as a Gaussian N(m_s, P_s·I) and every
    snapshot is a per-particle Kalman update (weights get the marginal likelihood).  The particle shows the old-path
    fit up to ``tau_ref`` (display time of the newest snapshot at entry), then a straight run to p0 (reached at its
    last drawn tick ``t_end_s``: b = frac), p0 during the end/junction pause (b = 1), then its new path
    ``bank.a + bank.h0·p0`` from its tick 0 at t0_s (b = h0: the start point's weight in the replica)."""

    def __init__(self, bank: _Bank, t0: np.ndarray, m0: np.ndarray, P0: np.ndarray, fc, tau_ref: float, T: float,
                 jx: float, lo, hi, sg: int, T_tol: float, lim: int, c_lo, c_hi, sigma_min: float = 1.0,
                 kappa: float = 1.0, eps: float = 0.01, prune: float = 1e-5, max_q: int = 1024, sb: int = 20) -> None:
        self.S, self.K = bank.S, bank.K
        self.ar = np.arange(self.S)
        self.T, self.jx = float(T), float(jx)
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.fc, self.tau_ref = fc, float(tau_ref)
        self.g_ref = TrackFit.evaluate(fc, self.tau_ref)[0]
        self.sg, self.sb, self.T_tol, self.lim = int(sg), int(sb), float(T_tol), int(lim)
        self.c_lo, self.c_hi = np.asarray(c_lo, float), np.asarray(c_hi, float)
        self.sigma_min, self.kappa, self.eps = float(sigma_min), float(kappa), float(eps)
        self.prune, self.max_q = float(prune), int(max_q)
        self.flag_lim = inside_limit(self.T_tol, True) + 0.5
        self.bank = bank
        self.m = np.asarray(m0, float).copy()           # (S, 2) p0 mean
        self.P = np.broadcast_to(np.asarray(P0, float), (self.S,)).copy()  # (S,) p0 variance per axis
        self.set_t0(np.asarray(t0, float))
        self.logw = np.zeros(self.S)
        self._w = None
        self.n_snap = 0
        self.n_new_snap = 0
        self.n_flag = 0
        self.last_flag_key = None
        self.p0_prior = self.m.mean(axis=0)
        self.t0_prior = float(np.mean(self.t0))

    # -- particles -------------------------------------------------------------------------------------------
    def set_t0(self, t0: np.ndarray) -> None:
        self.t0 = np.broadcast_to(np.asarray(t0, float), (self.S,)).copy()
        self.tend = self.t0 - (1.0 + self.jx) * self.T
        self._run = np.maximum(self.tend + 0.5 * self.T - self.tau_ref, 1e-3)  # straight-run duration to p0

    @property
    def w(self) -> np.ndarray:
        if self._w is None:
            w = np.exp(self.logw - self.logw.max())
            self._w = w / w.sum()
        return self._w

    def _set_logw(self, lw: np.ndarray) -> None:
        self.logw = lw - lw.max()
        self._w = None

    def ess(self) -> float:
        w = self.w
        return float(1.0 / np.sum(w * w))

    def tick_time(self, t) -> np.ndarray:
        """Per particle: the time of the last grid tick ≤ t (the grid runs through the junction pause)."""
        return self.t0 + np.floor((np.asarray(t, float) - self.t0) / self.T) * self.T

    def green_ab(self, t) -> tuple[np.ndarray, np.ndarray]:
        """(a (S, 2), b (S,)) with the green displayed at time(s) t = a + b·p0 (old-path ticks at display mid-time)."""
        t = np.broadcast_to(np.asarray(t, float), (self.S,))
        i = np.floor((t - self.t0) / self.T).astype(np.int64)
        ic = np.clip(i, 0, self.K - 1)
        a_new = self.bank.a[self.ar, ic]
        b_new = self.bank.h0[self.ar, ic]
        tk = np.minimum(self.t0 + i * self.T, self.tend) + 0.5 * self.T
        frac = np.clip((tk - self.tau_ref) / self._run, 0.0, 1.0)
        a_old = TrackFit.evaluate(self.fc, np.minimum(tk, self.tau_ref)) - frac[:, None] * self.g_ref[None, :]
        new = i >= 0
        return np.where(new[:, None], a_new, a_old), np.where(new, b_new, frac)

    def green_at(self, t) -> np.ndarray:
        """(S, 2) posterior-mean green of every particle displayed at time(s) t (clipped like the app)."""
        a, b = self.green_ab(t)
        return np.minimum(np.maximum(a + b[:, None] * self.m, self.lo), self.hi)

    def _sigma(self, X: np.ndarray, extra: float = 0.0) -> float:
        w = self.w
        mu = w @ X
        sd = np.sqrt(np.maximum(w @ (X - mu) ** 2, 0.0))
        s = self.kappa * float(sd.mean()) * self.ess() ** (-1.0 / 6.0)
        return math.sqrt(max(self.sigma_min, s) ** 2 + extra * extra)

    # -- observations ------------------------------------------------------------------------------------------
    def condition_snapshot(self, tau: float, g, noise: float = 0.0) -> None:
        a, b = self.green_ab(tau)
        X = a + b[:, None] * self.m
        s2 = self._sigma(X, noise) ** 2
        y = np.asarray(g, float)[None, :] - X
        Sv = b * b * self.P + s2
        p_new = float(self.w @ (tau >= self.t0))
        self._set_logw(self.logw - np.sum(y * y, axis=1) / (2.0 * Sv) - np.log(Sv))
        K = self.P * b / Sv
        self.m = self.m + K[:, None] * y
        self.P = self.P - K * b * self.P
        self.n_snap += 1
        if p_new > 0.5:
            self.n_new_snap += 1

    def late(self, tau: float, g, gate: float) -> bool:
        """True when the snapshot follows the old path although (almost) every particle has switched."""
        p_old = float(self.w @ (tau < self.t0))
        if p_old > 0.02:
            return False
        d_old = float(np.abs(TrackFit.evaluate(self.fc, tau)[0] - np.asarray(g, float)).max())
        X = self.green_at(tau)
        d_new = float(self.w @ np.abs(X - np.asarray(g, float)).max(axis=1))
        return d_old < gate and d_old < 0.5 * d_new

    def rep_key(self, tq: float, b_cur, b_prev, t_apply: float) -> tuple:
        t0m = float(self.w @ self.t0)
        k = math.floor((tq - t0m) / self.T)
        tt = t0m + k * self.T
        bb = b_cur if tt >= t_apply else b_prev
        return k, int(bb[0]), int(bb[1])

    def condition_flags(self, tq: float, ex: bool, ey: bool, b_cur, b_prev, t_apply: float) -> None:
        """Flags of the tick scored before TX time ``tq`` (module doc: per-particle tick and blue).  The flag rule
        |Pg − c| > 2T is smoothed by Φ(·/σ) with σ² = σ_k² + b²·P (the particle's own p0 uncertainty) and a lapse;
        flags reweight the particles but do not update their p0 Gaussians."""
        tt = self.tick_time(tq)
        tt = np.where((tq >= self.tend) & (tq < self.t0), self.tend, tt)  # pause: last drawn tick
        a, b = self.green_ab(tt + 1e-6)
        X = np.minimum(np.maximum(a + b[:, None] * self.m, self.lo), self.hi)
        pb = np.where((tt >= t_apply)[:, None], np.asarray(b_cur, float)[None, :],
                      np.asarray(b_prev, float)[None, :])
        sig = np.sqrt(self._sigma(X) ** 2 + b * b * self.P)
        d = np.abs(X - (pb - float(self.sg - self.sb)))
        p = ndtr((d - self.flag_lim) / sig[:, None])
        p = 0.5 * self.eps + (1.0 - self.eps) * p
        lx = p[:, 0] if ex else 1.0 - p[:, 0]
        ly = p[:, 1] if ey else 1.0 - p[:, 1]
        self._set_logw(self.logw + np.log(np.maximum(lx, 1e-300)) + np.log(np.maximum(ly, 1e-300)))
        self.n_flag += 1

    # -- decisions -----------------------------------------------------------------------------------------------
    def _support(self) -> tuple[np.ndarray, np.ndarray]:
        w = self.w
        keep = np.flatnonzero(w > self.prune * w.max())
        wk = w[keep] / w[keep].sum()
        if keep.size > self.max_q:
            pos = (np.arange(self.max_q) + 0.5) / self.max_q
            j = np.minimum(np.searchsorted(np.cumsum(wk), pos), keep.size - 1)
            u, cnt = np.unique(j, return_counts=True)
            keep, wk = keep[u], cnt / float(self.max_q)
        return keep, wk

    def choose(self, times, weights=None, old=None) -> tuple[np.ndarray, dict]:
        """Integer green-space target maximising Σ_j ω_j P(inside at time t_j) (coarse-to-fine grid) over the
        particles' posterior-mean greens.  ``old`` (J, 2): the green to use for particles still on the old path at
        t_j (the base controller's forecast, which tracks the old path better than the end-point model)."""
        keep, w = self._support()
        J = len(times)
        om = np.full(J, 1.0 / J) if weights is None else np.asarray(weights, float) / np.sum(weights)
        cols = []
        for j, t in enumerate(times):
            g = self.green_at(t)[keep]
            if old is not None:
                on_old = (t < self.tend[keep])[:, None]
                g = np.where(on_old, np.asarray(old[j], float)[None, :], g)
            cols.append(g)
        G = np.stack(cols, axis=1)  # (Q, J, 2)
        X = G[..., 0].ravel()
        Y = G[..., 1].ravel()
        Wq = (w[:, None] * om[None, :]).ravel()
        c, p_in = best_target(X, Y, Wq, self.lim, self.c_lo, self.c_hi)
        mu = Wq @ np.stack([X, Y], axis=1)
        sd = np.sqrt(np.maximum(Wq @ (np.stack([X, Y], axis=1) - mu) ** 2, 0.0))
        return c, {"p_in": p_in, "sd": float(np.hypot(sd[0], sd[1])), "mean": mu, "q": int(keep.size)}

    def posterior(self) -> dict:
        w = self.w
        t0m = float(w @ self.t0)
        t0sd = float(math.sqrt(max(w @ (self.t0 - t0m) ** 2, 0.0)))
        return {"t0": t0m, "t0_sd": t0sd, "p0": w @ self.m}


def best_target(X: np.ndarray, Y: np.ndarray, Wq: np.ndarray, lim: int, c_lo, c_hi) -> tuple[np.ndarray, float]:
    """Integer c maximising Σ Wq·1[|X − cx| ≤ lim ∧ |Y − cy| ≤ lim] (``JunctionPF.choose`` with λ = 0, for
    arbitrary per-particle points): a grid of ≤ 41 × 41 candidates, then the full-resolution cell around the best."""
    lo = np.clip(np.array([X.min(), Y.min()]) - lim, c_lo, c_hi)
    hi = np.clip(np.array([X.max(), Y.max()]) + lim, c_lo, c_hi)
    st = max(1, math.ceil(float((hi - lo).max()) / 40.0))

    def scores(cx, cy):
        ix = (np.abs(X[:, None] - cx[None, :]) <= lim).astype(np.float32)
        iy = (np.abs(Y[:, None] - cy[None, :]) <= lim).astype(np.float32)
        return ((ix * Wq[:, None].astype(np.float32)).T @ iy).astype(np.float64)

    cx = np.arange(math.floor(lo[0]), math.ceil(hi[0]) + 1, st, dtype=float)
    cy = np.arange(math.floor(lo[1]), math.ceil(hi[1]) + 1, st, dtype=float)
    s = scores(cx, cy)
    i, j = _argmax_centre(s)
    if st > 1:
        fx = np.unique(np.clip(np.arange(cx[i] - st + 1, cx[i] + st), c_lo[0], c_hi[0]))
        fy = np.unique(np.clip(np.arange(cy[j] - st + 1, cy[j] + st), c_lo[1], c_hi[1]))
        s2 = scores(fx, fy)
        i2, j2 = _argmax_centre(s2)
        c = np.array([fx[i2], fy[j2]])
    else:
        c = np.array([cx[i], cy[j]])
    c = np.rint(c).astype(np.int64)
    ok = (np.abs(X - c[0]) <= lim) & (np.abs(Y - c[1]) <= lim)
    return c, float(Wq @ ok)


# ============================================================================================ controller
class JunctionPFController:
    """``lead`` + the deployable junction particle filter (module docstring).  Knobs:

    ``S`` particles, ``K`` new-path ticks per particle, ``chunk`` bank particles built per pre-window command;
    ``margin_sigma`` / ``margin_ticks`` window entry before the predicted last tick; ``max_sigma_ticks`` no
    predicted window while σ_t is larger (fallback windows only); ``exit_ticks`` hard window length after the
    posterior t0, ``exit_min_ticks`` / ``exit_snaps`` / ``exit_sd`` / ``exit_agree_px`` early hand-back;
    ``q_early`` / ``q_late`` / ``late_ms`` t0 prior mixture; ``p0_sigma`` px spread of δ; ``fit_n`` / ``fit_deg``
    old-path fit; ``kappa`` / ``eps`` / ``sigma_min`` likelihood smoothing; ``use_flags`` greedy (True) or
    passive; ``nu_ms`` assumed one-way network delay; ``n_query`` scoring times per command."""

    name = "jpf"

    def __init__(self, profile: str | None = None, tuned=None, lead_kw: dict | None = None, S: int = 2048,
                 K: int = 48, chunk: int = 256, margin_sigma: float = 2.0, margin_ticks: float = 2.0,
                 max_sigma_ticks: float = 12.0, exit_ticks: float = 40.0, exit_min_ticks: float = 14.0,
                 exit_snaps: int = 3, exit_sd: float = 4.0, exit_agree_px: float | None = None,
                 q_early: float = 0.15, q_late: float = 0.15, late_ms: float = 60.0, p0_sigma: float = 2.0,
                 fit_n: int = 6, fit_deg: int = 1, kappa: float = 1.0, eps: float = 0.01, sigma_min: float = 1.0,
                 use_flags: bool = True, nu_ms: float = 0.1, n_query: int = 2, prep_ms: float = 250.0,
                 late_gate_px: float = 6.0, rescue_p: float = 0.3, cold_start_ms: float = 5.0,
                 old_lead: bool = True,
                 p0_rel: float = 0.2,
                 oracle_timing: bool = False, oracle_sigma_ms: float = 0.0, oracle_p0: bool = True,
                 seed: int = 0, expose_lead: bool = False) -> None:
        from chase.classical.registry import make

        self.base = make("lead", profile=profile, tuned=tuned, **(lead_kw or {}))
        self.name = "jpf_oracle_timing" if oracle_timing else "jpf"
        self.S, self.K, self.chunk = int(S), int(K), int(chunk)
        self.margin_sigma, self.margin_ticks = float(margin_sigma), float(margin_ticks)
        self.max_sigma_ticks = float(max_sigma_ticks)
        self.exit_ticks, self.exit_min_ticks = float(exit_ticks), float(exit_min_ticks)
        self.exit_snaps, self.exit_sd = int(exit_snaps), float(exit_sd)
        self.exit_agree_px = exit_agree_px
        self.q_early, self.q_late, self.late_ms = float(q_early), float(q_late), float(late_ms)
        self.p0_sigma = float(p0_sigma)
        self.fit_n, self.fit_deg = int(fit_n), int(fit_deg)
        self.kappa, self.eps, self.sigma_min = float(kappa), float(eps), float(sigma_min)
        self.use_flags = bool(use_flags)
        self.nu_ms = float(nu_ms)
        self.n_query = int(n_query)
        self.prep_ms = float(prep_ms)
        self.late_gate_px = float(late_gate_px)
        self.rescue_p = float(rescue_p)
        self.cold_start_ms = float(cold_start_ms)
        self.old_lead = bool(old_lead)
        self.p0_rel = float(p0_rel)
        self.oracle_timing = bool(oracle_timing)
        self.oracle_sigma_ms, self.oracle_p0 = float(oracle_sigma_ms), bool(oracle_p0)
        self.seed = int(seed)
        # expose_lead: record in ``lead_cmd`` the command the internal lead would have sent at this command()
        # (inside a window: lead's target + offset, clipped, computed side-effect free, no dither; outside: the
        # command actually returned, which is lead's).  Monitoring / blend-gate SAC only: never changes the command.
        self.expose_lead = bool(expose_lead)
        self.lead_cmd: tuple[int, int] | None = None
        self.cfg = None

    # -- protocol ----------------------------------------------------------------------------------------------
    @property
    def delay(self):
        return self.base.delay

    def reset(self, cfg) -> None:
        self.cfg = cfg
        self.base.reset(cfg)
        b = self.base
        self.sg = int(b.sg)
        self.off = int(b.offset)
        self.T_tol = 0.5 * float(b.two_t)
        self.lim = inside_limit(self.T_tol, strict=False)  # ceil(2T) − 1: inside under either strictness
        self.N = int(cfg.speed)
        self.table = get_table(self.N, self.K)
        self.clock = JunctionClock(self.N, cfg.tick_ms_guess)
        self.fit = TrackFit(self.fit_n, self.fit_deg)
        self.rng = np.random.default_rng(self.seed)
        self.bank: _Bank | None = None
        self.bank_key: float | None = None
        self.win: _Window | None = None
        self.win_info: dict = {}
        self.ack: dict[int, tuple[float, float]] = {}  # seq -> (t_ack, t_prev_pkt)
        self.t_prev_pkt = None
        self.snaps: deque[tuple[float, np.ndarray]] = deque(maxlen=4)
        self.n_snap_total = 0
        self.t_last_exit = -1e18
        self.done_t0 = -1e18
        self.done_pid = -1
        self.junction_log: list[dict] = []
        self.cmd_ms: list[float] = []
        self.win_cmd_ms: list[float] = []
        self.obs_ms: list[float] = []
        self.n_windows = self.n_fallback = self.n_late = self.n_false_alarm = self.n_rescue = 0
        self.last = dict(b.last)
        self.last_info = {"p_in": float("nan"), "sd": float("nan"), "target": None}
        self.lead_cmd = None

    # -- packets ---------------------------------------------------------------------------------------------------
    def observe(self, t_us: int, gx: int, gy: int, f8: int, f9: int, ex: bool, ey: bool) -> None:
        t0p = time.perf_counter()
        t = t_us / US_PER_MS
        b = self.base
        clk = b.clock
        prev_t, prev_timed, n0 = clk.t_change_real, clk.timed, clk.n_changes
        nj0, act0 = b.n_junctions, b.delay.active_seq
        b.observe(t_us, gx, gy, f8, f9, ex, ey)
        act = b.delay.active_seq
        if act != act0 and act >= 0:
            self.ack[act] = (t, self.t_prev_pkt if self.t_prev_pkt is not None else t)
            if len(self.ack) > 256:
                for k in sorted(self.ack)[:128]:
                    del self.ack[k]
        if self.t_prev_pkt is None:  # cold start: path 0 began within ~a tick before the first packet
            self.clock.cands.append(t - self.cold_start_ms)
        self.t_prev_pkt = t
        if clk.n_changes > n0:
            R = clk.refresh_ms
            since = clk.t_change_real - prev_t
            tau = (prev_t if prev_timed and 0.6 * R <= since <= 1.5 * R else clk.t_change_real - R) - self.nu_ms
            self._snapshot(tau, np.asarray(clk.value, float))
        if b.n_junctions > nj0:
            self._lead_junction(t)
        if self.win is not None and self.use_flags:
            self._flags(t, bool(ex), bool(ey))
        self.obs_ms.append(1e3 * (time.perf_counter() - t0p))

    def _snapshot(self, tau: float, g: np.ndarray) -> None:
        self.n_snap_total += 1
        self.fit.add(tau, g)
        self.snaps.append((tau, g))
        w = self.win
        if w is None:
            return
        if not self.oracle_timing and self.win_info.get("mode") == "pred" and w.late(tau, g, self.late_gate_px):
            self._late(tau)
            return
        w.condition_snapshot(tau, g, noise=float(self.base.clock.sigma_noise))

    def _flags(self, t: float, ex: bool, ey: bool) -> None:
        d = self.base.delay
        a = d.active_seq
        if a < 1 or not d.log:
            return
        s0 = d.log[0].seq
        ia = a - s0
        if ia < 1 or ia >= len(d.log):
            return
        cur, prev = d.log[ia], d.log[ia - 1]
        lo, hi = self.base.pane.lo, self.base.pane.hi
        b_cur = np.minimum(np.maximum(np.array([cur.x, cur.y]), lo), hi)
        b_prev = np.minimum(np.maximum(np.array([prev.x, prev.y]), lo), hi)
        t_ack, t_pp = self.ack.get(a, (t, t))
        t_apply = min(max(cur.t_send + d.d_hat_ms, t_pp - self.nu_ms), t_ack - self.nu_ms)
        tq = t - self.nu_ms
        w = self.win
        key = w.rep_key(tq, b_cur, b_prev, t_apply)
        if key == w.last_flag_key:
            return
        w.last_flag_key = key
        w.condition_flags(tq, ex, ey, b_cur, b_prev, t_apply)

    # -- timing ----------------------------------------------------------------------------------------------------
    def _oracle(self, t: float) -> dict | None:
        src = ORACLE[0]
        return None if src is None else src.junction_info(t)

    def _prediction(self, t: float) -> dict | None:
        """{t0, sigma, T, jx, p0 (oracle only), pid (oracle only)} of the next junction or None."""
        if self.oracle_timing:
            o = self._oracle(t)
            if o is None or o["next_pid"] <= self.done_pid:
                return None
            return {"t0": o["t0_next"], "sigma": 0.0, "T": o["T"], "jx": o["jx"], "p0": np.asarray(o["p0_next"]),
                    "pid": o["next_pid"]}
        p = self.clock.predict(t)
        if p is None:
            return None
        t0, sig = p
        if sig > self.max_sigma_ticks * self.clock.T:
            return None
        return {"t0": t0, "sigma": sig, "T": self.clock.T, "jx": self.clock.jx, "p0": None, "pid": -1}

    def _pane(self) -> tuple[int, int]:
        hi = self.base.pane.hi
        return int(hi[0]) + 28, int(hi[1]) + 28

    def _start_bank(self, p0_build, key: float) -> None:
        pw, ph = self._pane()
        self.bank = _Bank(self.table, self.S, p0_build, pw, ph, self.rng, chunk=self.chunk)
        self.bank_key = key

    def _fc(self, drop_last: int = 0):
        fc = self.fit.coef(drop_last)
        if fc is None:
            g = self.base.green.astype(float)
            fc = (0.0, 1.0, g[None, :], 1.0)
        return fc

    def _sample_t0(self, t0: float, sig: float, T: float, t_lo: float) -> np.ndarray:
        S = self.S
        rng = self.rng
        u = rng.random(S)
        core = t0 + sig * rng.standard_normal(S)
        early = rng.uniform(t0 - 3.0 * sig - 3.0 * T, t0, S)
        late = t0 + rng.uniform(0.0, self.late_ms, S)
        out = np.where(u < self.q_early, early, np.where(u < self.q_early + self.q_late, late, core))
        return out if t_lo is None else np.maximum(out, t_lo)

    def _enter(self, t: float, pred: dict, mode: str, t_lo: float | None = None,
               recent: list | None = None) -> None:
        T, jx = float(pred["T"]), float(pred["jx"])
        drop = 0 if mode != "fallback" else min(2, max(len(self.fit) - 2, 0))
        fc = self._fc(drop)
        tau_ref = self.fit.buf[len(self.fit.buf) - 1 - drop][0] if len(self.fit) else t
        if mode == "oracle" and self.oracle_sigma_ms <= 0:
            t0s = np.full(self.S, float(pred["t0"]))
        elif mode == "fallback":
            t0s = self.rng.uniform(t_lo, pred["t0"], self.S)
        else:
            t0s = self._sample_t0(pred["t0"], self.oracle_sigma_ms if mode == "oracle" else pred["sigma"], T, t_lo)
        tend = t0s - (1.0 + jx) * T
        if mode == "oracle" and self.oracle_p0:
            m0 = np.repeat(np.asarray(pred["p0"], float)[None, :], self.S, axis=0)
            P0 = np.full(self.S, 0.01)
        else:
            # the end point: the fit extrapolated to the particle's last tick, spread ∝ speed × horizon
            m = TrackFit.evaluate(fc, tend + 0.5 * T)
            v = float(np.abs(TrackFit.evaluate(fc, tau_ref + 1.0)[0] - TrackFit.evaluate(fc, tau_ref)[0]).max())
            h = np.maximum(tend + 0.5 * T - tau_ref, 0.0)
            sd = np.sqrt(self.p0_sigma ** 2 + fc[3] ** 2 + (self.p0_rel * v * h) ** 2)
            m0, P0 = m, sd * sd
        p0_c = np.median(m0, axis=0)
        if self.bank is None or float(np.abs(self.bank.p0_build - p0_c).max()) > 25.0:
            self._start_bank(p0_c, pred["t0"])
        self.bank.finish()
        b = self.base
        lo_box = b.pane.lo.astype(float)
        hi_box = b.pane.hi.astype(float)
        self.win = _Window(self.bank, t0s, m0, P0, fc, tau_ref, T, jx, lo_box, hi_box, self.sg, self.T_tol, self.lim,
                           lo_box - self.off, hi_box - self.off, sigma_min=self.sigma_min, kappa=self.kappa,
                           eps=self.eps)
        self.win_info = {"mode": mode, "t_enter": t, "t0_pred": float(pred["t0"]), "sigma": float(pred["sigma"]),
                         "pid": int(pred.get("pid", -1)), "p0_pred": self.win.p0_prior.copy(), "T": T,
                         "nj": int(b.n_junctions)}
        self.n_windows += 1
        noise = float(b.clock.sigma_noise)
        for tau, g in (recent or []):
            self.win.condition_snapshot(tau, g, noise)

    def _exit(self, t: float) -> None:
        w, info = self.win, self.win_info
        post = w.posterior()
        rec = dict(info)
        rec.update({"t_exit": t, "t0_post": post["t0"], "t0_sd": post["t0_sd"], "p0_post": post["p0"],
                    "n_snap": w.n_snap, "n_new_snap": w.n_new_snap, "n_flag": w.n_flag})
        self.junction_log.append(rec)
        saw = w.n_new_snap >= 2 and self.snaps and float(w.w @ (w.t0 < self.snaps[-1][0])) > 0.9
        rec["anchored"] = False
        if self.oracle_timing:
            self.done_pid = max(self.done_pid, info["pid"])
        elif saw:
            rec["anchored"] = self.clock.add_start(post["t0"], post["t0_sd"],
                                                   info["t0_pred"] if info["mode"] == "pred" else None)
        self.done_t0 = info["t0_pred"] if info["mode"] == "pred" else post["t0"]
        self.fit.keep_after(post["t0"])
        self.win = None
        self.bank = None
        self.t_last_exit = t

    def _late(self, tau: float) -> None:
        """The old path is still running after (almost) every particle switched: restart the window later."""
        info = self.win_info
        self.n_late += 1
        self.clock.offset_ms += max(tau + 2.0 * info["T"] - info["t0_pred"], 0.0)
        self.win = None
        self.bank = None

    def _lead_junction(self, t: float) -> None:
        """lead restarted on a snapshot jump: outside a window open a fallback window; inside one whose posterior
        says the junction has not happened yet, re-draw every particle's t0 from the fallback prior (rescue)."""
        if self.oracle_timing or self.n_snap_total < 6 or len(self.snaps) < 3:
            return
        if self.win is not None:
            w = self.win
            tau_det, tau_p2 = self.snaps[-1][0], self.snaps[-3][0]
            if self.win_info["mode"] == "pred" and float(w.w @ (w.t0 <= tau_det)) < self.rescue_p:
                self.n_rescue += 1
                w.set_t0(self.rng.uniform(tau_p2 - w.T, tau_det, w.S))
                w._set_logw(np.zeros(w.S))
                w.last_flag_key = None
                noise = float(self.base.clock.sigma_noise)
                for tau, g in list(self.snaps)[-3:]:
                    w.condition_snapshot(tau, g, noise)
                self.win_info["rescued"] = True
            return
        if t - self.t_last_exit < 0.3 * self.clock.P:
            return  # lead re-locking after a window we already handled
        tau_det, tau_p2 = self.snaps[-1][0], self.snaps[-3][0]
        if not self.clock.plausible(tau_det):
            self.n_false_alarm += 1  # far from any possible junction: a UI stall or a forecast miss
            return
        T = self.clock.T
        self.n_fallback += 1
        pred = {"t0": tau_det, "sigma": (tau_det - tau_p2) / math.sqrt(12.0), "T": T, "jx": self.clock.jx}
        self.bank = None
        self._enter(t, pred, "fallback", t_lo=tau_p2 - T, recent=list(self.snaps)[-2:])

    # -- commands ----------------------------------------------------------------------------------------------------
    def _maybe_enter(self, t: float) -> None:
        pred = self._prediction(t)
        if pred is None or (not self.oracle_timing and abs(pred["t0"] - self.done_t0) < 0.5 * self.clock.P):
            return  # (the junction of the last window: never twice)
        T, jx = pred["T"], pred["jx"]
        t_end = pred["t0"] - (1.0 + jx) * T
        if self.oracle_timing:
            t_enter = t_end - self.margin_ticks * T
        else:
            t_enter = t_end - self.margin_sigma * pred["sigma"] - self.margin_ticks * T
        if t < t_enter - self.prep_ms:
            return
        if self.bank is None or self.bank_key is None or abs(self.bank_key - pred["t0"]) > 0.5 * self.clock.P:
            p0b = pred["p0"] if pred["p0"] is not None else TrackFit.evaluate(self._fc(), t_end + 0.5 * T)[0]
            self._start_bank(p0b, pred["t0"])
        if t < t_enter:
            self.bank.step()
            return
        self._enter(t, pred, "oracle" if self.oracle_timing else "pred")

    def _query_times(self, t: float) -> list[float]:
        d = self.base.delay
        hold = self.base.smith.hold_window_ms()
        J = max(1, self.n_query)
        return [t + d.d_hat_ms + hold * (j + 0.5) / J for j in range(J)]

    def _lead_command(self, t: float) -> tuple[int, int]:
        """The command lead's ``command(t)`` would send now (before its dither), without recording anything:
        ``FilterController.command`` minus ``delay.record_command`` (and minus the predictor reset of a diverged
        forecast, which echoes the green as there)."""
        b = self.base
        base = b.green.astype(np.int64)
        if b.predictor.n_samples > 0:
            c, fc = b.smith.target(t, b.two_t)
            m = np.asarray(fc.mean, float)
            if np.all(np.isfinite(m)) and np.all(np.abs(m) < 1e6):
                base = np.asarray(c, np.int64)
        cmd = b.pane.clip(base + b.offset)
        return int(cmd[0]), int(cmd[1])

    def command(self, t_us: int) -> tuple[int, int]:
        t0p = time.perf_counter()
        t = t_us / US_PER_MS
        if self.win is None:
            self._maybe_enter(t)
        w = self.win
        if w is not None and self.oracle_timing:
            o = self._oracle(t)
            wp = self.win_info["pid"]
            # the true (or scheduled) first tick
            if o is not None and self.oracle_sigma_ms <= 0 and (o["pid"] == wp or o["next_pid"] == wp):
                t0_true = o["t0_cur"] if o["pid"] == wp else o["t0_next"]
                if np.isfinite(t0_true):
                    w.set_t0(np.full(w.S, float(t0_true)))
        if w is not None:
            post_t0 = float(w.w @ w.t0)
            k_now = (t - post_t0) / w.T
            times = self._query_times(t)
            old = None
            pr = self.base.predictor
            if self.old_lead and pr.n_samples >= 2:
                old = [pr.forecast(tq - pr.t_last)[0] for tq in times]
            c, info = w.choose(times, old=old)
            done = k_now >= self.exit_ticks
            if not done and k_now >= self.exit_min_ticks and w.n_new_snap >= self.exit_snaps \
                    and info["sd"] < self.exit_sd:
                agree = self.exit_agree_px if self.exit_agree_px is not None else 0.5 * self.lim
                if self.base.predictor.n_samples > 0:
                    lead_c, _fc = self.base.smith.target(t, self.base.two_t)  # lead's target, nothing recorded
                    done = float(np.abs(np.asarray(lead_c) - c).max()) <= agree
            if done:
                self._exit(t)
            else:
                b = self.base
                lead_cmd = self._lead_command(t) if self.expose_lead else None  # before this send is recorded
                cmd = b.pane.clip(c + self.off)
                seq, x, y = b.delay.record_command(t, int(cmd[0]), int(cmd[1]))
                self.last = {"horizon_ms": float(times[-1] - t), "pred_x": float(info["mean"][0]),
                             "pred_y": float(info["mean"][1]), "sigma_x": info["sd"], "sigma_y": info["sd"],
                             "base_x": int(c[0]), "base_y": int(c[1]), "cmd_x": int(x), "cmd_y": int(y),
                             "seq": int(seq)}
                self.last_info = {"p_in": info["p_in"], "sd": info["sd"], "target": c}
                self.lead_cmd = lead_cmd
                ms = 1e3 * (time.perf_counter() - t0p)
                self.cmd_ms.append(ms)
                self.win_cmd_ms.append(ms)
                return int(x), int(y)
        x, y = self.base.command(t_us)
        self.last = dict(self.base.last)
        self.lead_cmd = (int(x), int(y)) if self.expose_lead else None
        self.cmd_ms.append(1e3 * (time.perf_counter() - t0p))
        return x, y

    # -- diagnostics ---------------------------------------------------------------------------------------------------
    def diagnostics(self) -> dict:
        d = dict(self.base.diagnostics())
        d.update(self.last)
        t_now = self.base.delay.t_last_send if self.base.delay.t_last_send is not None else 0.0
        T = self.clock.T
        w = self.win
        g = self.base.green.astype(float)
        out = {"jpf_in_window": float(w is not None), "jpf_n_hat": float(self.clock.N), "jpf_tick_ms_hat": T,
               "jpf_period_ms_hat": self.clock.P, "jpf_sigma_t_ms": self.clock.sigma(),
               "jpf_windows": float(self.n_windows), "jpf_fallbacks": float(self.n_fallback),
               "jpf_late": float(self.n_late), "jpf_false_alarms": float(self.n_false_alarm),
               "jpf_cmd_ms_p50": float(np.median(self.cmd_ms)) if self.cmd_ms else float("nan"),
               "jpf_win_cmd_ms_p50": float(np.median(self.win_cmd_ms)) if self.win_cmd_ms else float("nan")}
        if w is not None:
            post = w.posterior()
            p0 = post["p0"]
            out.update({"jpf_ticks_to_end": (post["t0"] - (1.0 + w.jx) * w.T - t_now) / w.T,
                        "jpf_p0_rel_x": float(p0[0] - g[0]), "jpf_p0_rel_y": float(p0[1] - g[1]),
                        "jpf_p_in": float(self.last_info["p_in"]), "jpf_sd": float(self.last_info["sd"]),
                        "jpf_n_snap": float(w.n_snap), "jpf_n_flag": float(w.n_flag)})
            c = self.last_info["target"]
            out["jpf_target_rel_x"] = float(c[0] - p0[0]) if c is not None else 0.0
            out["jpf_target_rel_y"] = float(c[1] - p0[1]) if c is not None else 0.0
        else:
            pred = self._prediction(t_now) if (self.clock.measured or self.oracle_timing) else None
            if pred is not None:
                t_end = pred["t0"] - (1.0 + pred["jx"]) * pred["T"]
                p0 = TrackFit.evaluate(self._fc(), t_end + 0.5 * pred["T"])[0]
                out.update({"jpf_ticks_to_end": (t_end - t_now) / pred["T"], "jpf_p0_rel_x": float(p0[0] - g[0]),
                            "jpf_p0_rel_y": float(p0[1] - g[1])})
            else:
                out.update({"jpf_ticks_to_end": float("nan"), "jpf_p0_rel_x": 0.0, "jpf_p0_rel_y": 0.0})
            out.update({"jpf_p_in": float("nan"), "jpf_sd": float("nan"), "jpf_n_snap": 0.0, "jpf_n_flag": 0.0,
                        "jpf_target_rel_x": 0.0, "jpf_target_rel_y": 0.0})
        d.update(out)
        return d
