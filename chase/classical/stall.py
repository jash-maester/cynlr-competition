"""Stall-aware timing (``lead_sa`` / ``jpf_sa``): detect UI-thread stalls from the packet stream alone.

**What a stall looks like from the client** (``chase/sim/core.py``: a stall delays one UI tick by 10–100 ms).
The UI loop freezes the green *and the scoring*; the TX loop keeps running, keeps refreshing its snapshot every
R ≈ 39 ms (36 ms threshold checked per 6.5 ms TX iteration) and keeps sending packets — now with the same
position.  After the stall the green continues along the same path, ``L`` ms late: nothing jumps.  Every clock the
client runs on the green (lead's extrapolation, jpf's junction clock, jpf's p0 fit) silently slips by ``L``.

:class:`StallDetector` works on the distinct snapshots only (display time τ of each value as in ``junction_pf``).
Three estimates, in order of latency:

* **active** (in progress, as far as the stream shows it): the value has not changed for longer than
  ``active_factor``·R̂ although the last clean interval's speed says it should have moved ≥ ``min_px`` in one
  refresh.  Only stalls longer than ~one refresh can show up this way (the snapshot is 39–78 ms old, so in the
  sim's 10–60 ms range the stall has usually ended by the time it is visible).
* **provisional** (causal, at the sample that ends the stall interval): the along-track progress over the last
  interval falls short of the previous interval's speed by more than ``prov_thr_ms``.  Used by ``lead_sa`` to
  re-anchor at once; it cannot tell a stall from a hard deceleration (spline corners), so it is noisy.
* **final** (``na`` samples later): a least-squares step fit on the cumulative arc length against stall-free
  time ``u`` (display time minus the stalls already found, so neighbouring / overlapping stalls are measured
  separately), ``A_i = poly_deg(u_i) + β·1[i > j]`` over samples ``j−nb+1 … j+na``; ``L̂ = −β / A'``, accepted when
  ``L̂ > thr_ms`` and ``−β/sd(β) > z_thr``.  Windows that contain a junction (a sharp direction change with
  ≥ ``junk_px`` of motion) are skipped.  A stall straddling a capture is under-measured by the part before it when
  that part alone is not significant; ``two_step=True`` fits both parts but over-fits real (curved) paths: 4×
  the false positives on dev seeds, so it is off.

Totals: :meth:`total_between` sums final events plus the not-yet-settled provisional ones (an FP provisional that
the fit rejects disappears from the total).  Stalls during slow motion (< ~0.3 px/ms) are invisible at the
pixel level — a fundamental limit, not a tuning issue.

``lead_sa`` (:class:`StallAwareLeadController`): lead + (b) hold — a repeat sample (value unchanged for > 1.6 R̂)
with the green expected to move shifts the predictor's history by the repeat interval instead of feeding a
zero-motion sample — and, optionally, (a) re-anchoring (``reanchor``): at a sample whose along-track progress is
short of the previous velocity, the history is shifted by the deficit (the green continues on the same
trajectory, later), so the velocity does not collapse and the junction gate does not fire on the resumption.
(a) is off in ``lead_sa`` (alone it mistakes decelerations and junctions for stalls and loses badly) and on,
one shift at a time, inside ``jpf_sa``, where the window owns the junctions.

``jpf_sa`` (:class:`StallAwareJPF`): jpf on ``lead_sa`` whose junction clock runs on *stall-free* time
(``u = t − stalls before t``; the period, the error record and the prediction exclude measured stalls; a
prediction adds every stall measured since the anchor), whose old-path fit (p0) shifts pre-stall snapshots by the
stalls after them, whose open window shifts its particles' t0 (and the old-path fit) by stalls measured after it
opened, and which defers / widens a predicted window while a stall is visibly in progress.

Everything is default-off for the existing names (``lead`` / ``jpf`` unchanged); diagnostics add
``stall_active``, ``stall_elapsed_ms``, ``stalls_in_current_path_ms``, ``ticks_lost_estimate`` (SAC features:
``chase/rl/features.py`` ``stall_diag``).  Notes and results: ``NOTES_stall.md``.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from chase.classical.delay import SnapshotClock
from chase.classical.filters import LeadController, PaneEstimate
from chase.classical.junction_pf import JunctionClock, JunctionPFController, TrackFit

__all__ = ["STALL_DIAG_KEYS", "StallAwareJPF", "StallAwareJunctionClock", "StallAwareLeadController",
           "StallDetector", "StallEvent", "StallTrackFit", "along_deficit_ms", "make_jpf_sa", "make_lead_sa"]

US_PER_MS = 1000.0
STALL_DIAG_KEYS = ("stall_active", "stall_elapsed_ms", "stalls_in_current_path_ms", "ticks_lost_estimate")


def along_deficit_ms(dv, dt: float, v_ref, min_px: float = 4.0, lat_frac: float = 0.35) -> float:
    """Time deficit (ms) of a displacement ``dv`` over ``dt`` ms against the reference velocity ``v_ref`` (px/ms):
    ``dt − along/|v_ref|`` when the motion is along ``v_ref`` (lateral < max(3, lat_frac·|v|·dt), no reversal) and
    the green should have moved ≥ ``min_px``; NaN when the test does not apply."""
    v = np.asarray(v_ref, float)
    s = float(math.hypot(v[0], v[1]))
    if dt <= 0 or s * dt < min_px:
        return float("nan")
    u = v / s
    d = np.asarray(dv, float)
    along = float(d @ u)
    lat = abs(float(d[0] * u[1] - d[1] * u[0]))
    if lat >= max(3.0, lat_frac * s * dt) or along < -2.0:
        return float("nan")
    return dt - along / s


@dataclass
class StallEvent:
    onset_ms: float       # display-time onset estimate
    length_ms: float
    t_detect_ms: float    # client time the estimate was made
    step: int             # global sample index j: the step lies between samples j and j + 1
    z: float = 0.0
    final: bool = True
    first_ms: float = -1.0  # part of the stall before the capture of sample step + 1 (-1: all of it)

    def __post_init__(self) -> None:
        if self.first_ms < 0:
            self.first_ms = self.length_ms


class StallDetector:
    """Packet-stream UI-stall detector (module docstring).  Knobs: ``thr_ms`` / ``z_thr`` (final step fit),
    ``prov_thr_ms`` (provisional), ``nb`` / ``na`` samples before / after the step, ``deg`` of the smooth arc
    model, ``min_px`` (motion needed per interval for any test), ``active_factor`` (× R̂ without a change)."""

    def __init__(self, refresh_guess_ms: float = 36.0, tick_ms: float = 5.5, thr_ms: float = 8.0,
                 z_thr: float = 3.5, prov_thr_ms: float = 12.0, nb: int = 5, na: int = 4, deg: int = 2,
                 min_px: float = 4.0, active_factor: float = 1.35, junk_cos: float = 0.3, junk_px: float = 4.0,
                 min_speed: float = 0.02, s2_floor: float = 0.25, fit_prov: bool = False,
                 first_frac: float = 0.25, two_step: bool = False, sign_tol_ms: float = 3.0, nu_ms: float = 0.1,
                 min_isi_ms: float = 20.0, keep: int = 96) -> None:
        self.refresh_guess, self.tick_ms = float(refresh_guess_ms), float(tick_ms)
        self.thr_ms, self.z_thr, self.prov_thr_ms = float(thr_ms), float(z_thr), float(prov_thr_ms)
        self.nb, self.na, self.deg = int(nb), int(na), int(deg)
        self.min_px, self.active_factor = float(min_px), float(active_factor)
        self.junk_cos, self.junk_px, self.min_speed = float(junk_cos), float(junk_px), float(min_speed)
        self.s2_floor = float(s2_floor)
        self.fit_prov = bool(fit_prov)
        self.first_frac = float(first_frac)
        self.two_step, self.sign_tol_ms = bool(two_step), float(sign_tol_ms)
        self.nu_ms, self.min_isi_ms = float(nu_ms), float(min_isi_ms)
        self.keep = int(keep)
        self.reset()

    # ------------------------------------------------------------------------------------------ state
    def reset(self) -> None:
        self.clock = SnapshotClock(self.refresh_guess, self.tick_ms, self.min_isi_ms, valid_min=PaneEstimate.INSET,
                                   repeats=False)
        self.base = 0                        # global index of self.tau[0]
        self.tau: list[float] = []
        self.pos: list[np.ndarray] = []
        self.arc: list[float] = []
        self.junk: list[bool] = []
        self.prov: dict[int, float] = {}     # interval end index k -> provisional L (ms)
        self.events: list[StallEvent] = []  # never trimmed: stall-free time must stay consistent
        self._cache: tuple | None = None
        self.settled = -1                    # intervals with end index <= settled have a final decision
        self.version = 0                     # bumped whenever the estimated stall set changes
        self.t_now = 0.0
        self.active = False
        self.active_since_ms = 0.0
        self.n_active_episodes = 0
        self.last_speed = 0.0                # px/ms of the last clean interval (stall-corrected)
        self.last_dir = np.zeros(2)
        self.n_packets = 0

    @property
    def n(self) -> int:
        """Number of distinct samples seen (global index of the next one)."""
        return self.base + len(self.tau)

    @property
    def refresh_ms(self) -> float:
        return float(self.clock.refresh_ms)

    def _i(self, k: int) -> int:
        return k - self.base

    # ------------------------------------------------------------------------------------------ input
    def observe(self, t_ms: float, gx: int, gy: int) -> bool:
        """One packet (client ms).  Returns True when a new distinct sample was added."""
        self.n_packets += 1
        self.t_now = float(t_ms)
        clk = self.clock
        prev_t, prev_timed, n0 = clk.t_change_real, clk.timed, clk.n_changes
        clk.observe(t_ms, gx, gy)
        new = clk.n_changes > n0
        if new:
            R = clk.refresh_ms
            since = clk.t_change_real - prev_t
            tau = (prev_t if prev_timed and 0.6 * R <= since <= 1.5 * R else clk.t_change_real - R) - self.nu_ms
            if self.tau and tau <= self.tau[-1]:
                tau = self.tau[-1] + 1e-3
            self._add(tau, np.asarray(clk.value, float))
            if self.active:
                self.active = False
        self._update_active(t_ms)
        return new

    def _update_active(self, t_ms: float) -> None:
        clk = self.clock
        if not clk.timed or len(self.tau) < 2:
            return
        since = t_ms - clk.t_change_real
        R = clk.refresh_ms
        should_move = self.last_speed * R >= self.min_px
        act = since > self.active_factor * R and should_move
        if act and not self.active:
            self.n_active_episodes += 1
            self.active_since_ms = t_ms
            self.version += 1
        self.active = act

    def active_excess_ms(self, t_ms: float | None = None) -> float:
        """While active: the visible frozen span beyond one refresh (ms) — a lower bound of the stall so far."""
        if not self.active:
            return 0.0
        t = self.t_now if t_ms is None else float(t_ms)
        return max(0.0, t - self.clock.t_change_real - self.refresh_ms)

    def stall_elapsed_ms(self, t_ms: float | None = None) -> float:
        """While active: time since the last distinct value arrived (ms), else 0."""
        if not self.active:
            return 0.0
        t = self.t_now if t_ms is None else float(t_ms)
        return max(0.0, t - self.clock.t_change_real)

    def _add(self, tau: float, g: np.ndarray) -> None:
        k = self.n
        if self.tau:
            dv = g - self.pos[-1]
            step = float(math.hypot(dv[0], dv[1]))
            junk = False
            if len(self.pos) >= 2:
                dp = self.pos[-1] - self.pos[-2]
                sp = float(math.hypot(dp[0], dp[1]))
                if step > self.junk_px and sp > self.junk_px:
                    junk = float(dv @ dp) / (step * sp) < self.junk_cos
            self.arc.append(self.arc[-1] + step)
        else:
            dv, junk = None, False
            self.arc.append(0.0)
        self.tau.append(float(tau))
        self.pos.append(np.asarray(g, float))
        self.junk.append(bool(junk))
        if dv is not None:
            self._provisional(k, dv)
        self._final(k)
        if len(self.tau) > self.keep:
            cut = len(self.tau) - self.keep // 2
            self.tau, self.pos, self.arc, self.junk = self.tau[cut:], self.pos[cut:], self.arc[cut:], self.junk[cut:]
            self.base += cut
            self.prov = {kk: v for kk, v in self.prov.items() if kk >= self.base}

    def _interval(self, k: int) -> tuple[np.ndarray, float]:
        i = self._i(k)
        return self.pos[i] - self.pos[i - 1], self.tau[i] - self.tau[i - 1]

    def _provisional(self, k: int, dv: np.ndarray) -> None:
        i = self._i(k)
        dt = self.tau[i] - self.tau[i - 1]
        if i < 2 or self.junk[i] or self.junk[i - 1]:
            self.last_speed, self.last_dir = 0.0, np.zeros(2)
            return
        dvp, dtp = self._interval(k - 1)
        corr = self.prov.get(k - 1, 0.0)
        if (k - 2) in self.prov and (k - 1) in self.prov:
            corr = 0.0  # never chain three provisional stalls (a deceleration, not a stall)
        dtp_eff = max(dtp - corr, 0.25 * dtp)
        v_ref = dvp / dtp_eff
        d = along_deficit_ms(dv, dt, v_ref, self.min_px)
        if np.isfinite(d) and d > self.prov_thr_ms and not ((k - 2) in self.prov and (k - 1) in self.prov):
            L = min(d, dt)
            self.prov[k] = L
            self.version += 1
            self.last_speed = float(math.hypot(v_ref[0], v_ref[1]))
            self.last_dir = v_ref
        else:
            eff = max(dt, 1e-3)
            self.last_speed = float(math.hypot(dv[0], dv[1])) / eff
            self.last_dir = dv / eff

    def _known_before(self, ks: np.ndarray, j: int) -> np.ndarray:
        """Stall time already accounted for at each sample index in ``ks`` (final events: their first part from
        the sample after their step, all of it from the next one; unsettled provisional ones only with
        ``fit_prov``), ms."""
        out = np.zeros(ks.size)
        for e in self.events:
            if e.step >= j - self.nb - 3:
                out += np.where(ks == e.step + 1, e.first_ms, np.where(ks >= e.step + 2, e.length_ms, 0.0))
        if self.fit_prov:
            for k, L in self.prov.items():
                if k != j + 1 and k > self.settled:
                    out += np.where(ks >= k, L, 0.0)
        return out

    def _stepfit(self, j: int) -> tuple[float, float, float] | None:
        """(L̂, z, L̂₁) of an *additional* stall starting in the interval between samples j and j + 1, over samples
        j−nb+1 … j+na, or None.  Two step regressors (at j+1 and j+2) let a stall that straddles the capture of
        sample j+1 shift that sample only partly (L̂₁ = the part before it); L̂ is the total.  The arc length is
        fitted against stall-free time (display time minus the stalls already found), so neighbouring / overlapping
        stalls are measured separately."""
        lo, hi = self._i(j - self.nb + 1), self._i(j + self.na)
        if lo < 0 or hi >= len(self.tau):
            return None
        if any(self.junk[lo + 1:hi + 1]):
            return None
        ks = np.arange(j - self.nb + 1, j + self.na + 1)
        t = np.asarray(self.tau[lo:hi + 1]) - self._known_before(ks, j)
        A = np.asarray(self.arc[lo:hi + 1])
        jr = self._i(j) - lo
        tc = (t - t[jr]) / 100.0
        if np.any(np.diff(tc) <= 0):
            return None
        X = np.vander(tc, self.deg + 1, increasing=True)
        idx = np.arange(t.size)
        h1 = (idx > jr).astype(float)
        h2 = (idx > jr + 1).astype(float)
        X1 = np.column_stack([X, h1, h2]) if self.two_step else np.column_stack([X, h1])
        c, *_ = np.linalg.lstsq(X1, A, rcond=None)
        r = A - X1 @ c
        dof = max(t.size - X1.shape[1], 1)
        s2 = max(float(r @ r) / dof, self.s2_floor)
        try:
            cov = s2 * np.linalg.inv(X1.T @ X1)
        except np.linalg.LinAlgError:
            return None
        if self.two_step:
            b1, b2 = float(c[-2]), float(c[-1])
            var = float(cov[-2, -2] + cov[-1, -1] + 2.0 * cov[-2, -1])
        else:
            b1, b2, var = float(c[-1]), 0.0, float(cov[-1, -1])
        tm = 0.5 * (tc[jr] + tc[jr + 1])
        ds = sum(p * c[p] * tm ** (p - 1) for p in range(1, self.deg + 1)) / 100.0
        if ds <= self.min_speed:
            return None
        return -(b1 + b2) / ds, -(b1 + b2) / math.sqrt(max(var, 1e-12)), -b1 / ds

    def _final(self, k: int) -> None:
        j = k - self.na
        if j - self.nb + 1 < self.base:
            return
        res = self._stepfit(j)
        self.settled = j + 1
        changed = self.prov.pop(j + 1, None) is not None
        if res is not None:
            L, z, L1 = res
            L2 = L - L1
            ok = L > self.thr_ms and z > self.z_thr and L1 >= self.first_frac * L
            if ok and self.two_step:
                ok = L1 >= -self.sign_tol_ms and L2 >= -self.sign_tol_ms  # both parts are delays
            if ok:
                i = self._i(j)
                dt = self.tau[i + 1] - self.tau[i]
                L1 = float(min(max(L1, 0.0), L))
                if L - L1 < 0.25 * L:   # inside the interval: onset anywhere in it, take the middle
                    onset = self.tau[i] + max(0.0, 0.5 * (dt - L))
                else:                   # straddles the capture of sample j+1: frozen for L1 before it
                    onset = max(self.tau[i], self.tau[i + 1] - L1)
                self.events.append(StallEvent(onset, float(L), self.t_now, j, float(z), True, L1))
                changed = True
        if changed:
            self.version += 1

    # ------------------------------------------------------------------------------------------ queries
    def pending(self) -> list[StallEvent]:
        """Provisional stalls in intervals not yet settled by the step fit."""
        out = []
        for k, L in sorted(self.prov.items()):
            if k <= self.settled or k - 1 < self.base:
                continue
            i = self._i(k)
            dt = self.tau[i] - self.tau[i - 1]
            out.append(StallEvent(self.tau[i - 1] + max(0.0, 0.5 * (dt - L)), L, self.t_now, k - 1, 0.0, False))
        return out

    def all_events(self) -> list[StallEvent]:
        return list(self.events) + self.pending()

    def _arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """(sorted onsets, cumulative lengths with a leading 0), cached per ``version``."""
        if self._cache is None or self._cache[0] != self.version:
            ev = self.all_events()
            on = np.array([e.onset_ms for e in ev], float)
            ln = np.array([e.length_ms for e in ev], float)
            o = np.argsort(on, kind="stable")
            self._cache = (self.version, on[o], np.concatenate([[0.0], np.cumsum(ln[o])]))
        return self._cache[1], self._cache[2]

    def total_between(self, a: float, b: float = math.inf) -> float:
        """Sum of the estimated stall lengths with onset in (a, b] (final + pending), ms."""
        on, cs = self._arrays()
        if on.size == 0:
            return 0.0
        return float(cs[np.searchsorted(on, b, side="right")] - cs[np.searchsorted(on, a, side="right")])

    def total_before(self, t: float) -> float:
        return self.total_between(-math.inf, t)

    def total_after(self, t: float) -> float:
        return self.total_between(t, math.inf)

    def diagnostics(self, path_start_ms: float | None = None, tick_ms: float | None = None) -> dict:
        T = float(tick_ms) if tick_ms else self.tick_ms
        in_path = self.total_between(path_start_ms, math.inf) if path_start_ms is not None else 0.0
        in_path += self.active_excess_ms()
        return {"stall_active": float(self.active), "stall_elapsed_ms": self.stall_elapsed_ms(),
                "stalls_in_current_path_ms": in_path, "ticks_lost_estimate": in_path / max(T, 1e-3),
                "stall_n_events": float(len(self.events)), "stall_n_pending": float(len(self.pending())),
                "stall_last_ms": float(self.events[-1].length_ms) if self.events else 0.0,
                "stall_n_active": float(self.n_active_episodes)}


# ============================================================================================ lead_sa
class StallAwareLeadController(LeadController):
    """``lead`` + stall re-anchoring and hold (module docstring).  ``reanchor`` / ``hold`` toggle (a) / (b);
    ``prov_thr_ms`` is lead's own causal deficit threshold; ``stall_kw`` configures the (passive, diagnostic and
    shared with ``jpf_sa``) :class:`StallDetector`."""

    def __init__(self, reanchor: bool = False, hold: bool = True, prov_thr_ms: float = 12.0, min_px: float = 4.0,
                 max_chain: int = 2, lat_frac: float = 0.35, revert: bool = True, stall_kw: dict | None = None,
                 **kw) -> None:
        self.reanchor, self.hold, self.revert = bool(reanchor), bool(hold), bool(revert)
        self.max_chain, self.lat_frac = int(max_chain), float(lat_frac)
        self.prov_thr_ms, self.min_px = float(prov_thr_ms), float(min_px)
        self.stall_kw = dict(stall_kw or {})
        self.stall: StallDetector | None = None
        super().__init__(**kw)
        self.name = "lead_sa"

    def reset(self, cfg) -> None:
        super().reset(cfg)
        self.stall = StallDetector(cfg.snapshot_ms_guess, cfg.tick_ms_guess, **self.stall_kw)
        self._n_rep_seen = 0
        self._chain = 0
        self._pending = 0.0
        self.n_reanchor = 0
        self.n_revert = 0
        self.n_hold = 0
        self.reanchor_ms = 0.0

    def observe(self, t_us: int, gx: int, gy: int, f8: int, f9: int, ex: bool, ey: bool) -> None:
        self.stall.observe(t_us / US_PER_MS, gx, gy)
        super().observe(t_us, gx, gy, f8, f9, ex, ey)

    def _shift(self, L: float) -> None:
        p = self.predictor
        p.buf = deque([(t + L, z) for t, z in p.buf], maxlen=p.buf.maxlen)
        p.t_last += L

    @staticmethod
    def _refit(p) -> None:
        """Recompute LeadPredictor's v̂ / â from its buffer (LeadPredictor.update without a new sample)."""
        n = len(p.buf)
        if n < 2:
            return
        (t0, p0), (t1, p1) = p.buf[-2], p.buf[-1]
        v1 = (p1 - p0) / max(t1 - t0, 1e-6)
        if n >= 3 and p.order >= 2:
            tm, pm = p.buf[-3]
            v0 = (p0 - pm) / max(t0 - tm, 1e-6)
            p.a_hat = (v1 - v0) / max(0.5 * (t1 - tm), 1e-6)
            p.v_hat = v1 + 0.5 * p.a_hat * (t1 - t0)
        else:
            p.a_hat = np.zeros(2)
            p.v_hat = v1

    def _check_revert(self, t_meas: float, z: np.ndarray) -> None:
        """The sample after a re-anchor decides it: if the un-shifted history forecasts it better, the deficit was a
        deceleration (spline corner / junction), not a stall — undo the shift before the junction gate sees it."""
        L, self._pending = self._pending, 0.0
        p = self.predictor
        if len(p.buf) < 2:
            return
        dt = t_meas - p.t_last
        m_s = p.forecast(dt)[0]
        raw = deque([(t - L, g) for t, g in list(p.buf)[:-1]] + [p.buf[-1]], maxlen=p.buf.maxlen)
        shifted, v_s, a_s = p.buf, p.v_hat, p.a_hat
        p.buf = raw
        self._refit(p)
        m_r = p.p_hat + p.v_hat * dt + 0.5 * p.a_hat * dt * dt
        if float(np.hypot(*(z - m_r))) < float(np.hypot(*(z - m_s))):
            self.n_revert += 1
            self.reanchor_ms -= L
        else:
            p.buf, p.v_hat, p.a_hat = shifted, v_s, a_s

    def _ingest(self, t_meas: float, z: np.ndarray) -> None:
        p = self.predictor
        is_rep = self.clock.n_repeats != self._n_rep_seen
        self._n_rep_seen = self.clock.n_repeats
        if self._pending and not is_rep and self.revert:
            self._check_revert(t_meas, np.asarray(z, float))
        if p.n_samples >= 2 and len(p.buf) >= 2:
            v = np.asarray(p.v_hat, float)
            dt = t_meas - p.t_last
            if is_rep:
                if self.hold and float(np.hypot(v[0], v[1])) * dt >= self.min_px \
                        and np.allclose(z, p.buf[-1][1]):
                    # the value outlived a refresh although the green should have moved: frozen until t_meas
                    self._shift(dt)
                    self.n_hold += 1
                    return
            elif self.reanchor and self._chain < self.max_chain:
                d = along_deficit_ms(z - p.buf[-1][1], dt, v, self.min_px, self.lat_frac)
                if np.isfinite(d) and d > self.prov_thr_ms:
                    L = min(d, dt)
                    self._shift(L)
                    self.n_reanchor += 1
                    self.reanchor_ms += L
                    self._chain += 1
                    self._pending = L
                    super()._ingest(t_meas, z)
                    return
            if not is_rep:
                self._chain = 0
        super()._ingest(t_meas, z)

    def stall_diagnostics(self, path_start_ms: float | None = None, tick_ms: float | None = None) -> dict:
        if path_start_ms is None and self.n_junctions:
            path_start_ms = self.last_junction_t
        d = self.stall.diagnostics(path_start_ms, tick_ms)
        d.update({"stall_n_reanchor": float(self.n_reanchor), "stall_n_revert": float(self.n_revert),
                  "stall_n_hold": float(self.n_hold)})
        return d

    def diagnostics(self) -> dict:
        d = super().diagnostics()
        d.update(self.stall_diagnostics())
        return d


# ============================================================================================ jpf_sa
class StallAwareJunctionClock(JunctionClock):
    """:class:`JunctionClock` on stall-free time ``u = t − (stalls with onset ≤ t)``: anchors, spacings and errors
    exclude measured stalls; :meth:`predict` maps back by adding every stall measured so far (+ the visible part
    of one in progress when ``defer``).  The parent's methods call each other on u-time (``_raw``)."""

    def __init__(self, n_seg: int, tick_ms: float = 5.5, det: StallDetector | None = None, defer: bool = True,
                 **kw) -> None:
        self.det = det
        self.defer = bool(defer)
        self._raw = False
        super().__init__(n_seg, tick_ms, **kw)

    def _u(self, t: float) -> float:
        return t - self.det.total_before(t) if self.det is not None else t

    def _in_u(self, fn, *a):
        self._raw = True
        try:
            return fn(*a)
        finally:
            self._raw = False

    def add_start(self, t0: float, sd: float = 0.0, predicted: float | None = None) -> bool:
        if self._raw:
            return super().add_start(t0, sd, predicted)
        return self._in_u(super().add_start, self._u(t0), sd, None if predicted is None else self._u(predicted))

    def plausible(self, t0: float) -> bool:
        if self._raw:
            return super().plausible(t0)
        return self._in_u(super().plausible, self._u(t0))

    def lost(self, t: float) -> bool:
        if self._raw:
            return super().lost(t)
        return self._in_u(super().lost, self._u(t))

    def predict(self, t_now: float) -> tuple[float, float] | None:
        if self._raw or self.det is None:
            return super().predict(t_now)
        p = self._in_u(super().predict, self._u(t_now))
        if p is None:
            return p
        u0, sig = p
        t0 = u0 + self.det.total_before(math.inf)
        if self.defer:
            ex = self.det.active_excess_ms(t_now)
            if ex > 0:
                t0 += ex
                sig = math.hypot(sig, 0.5 * ex)
        return t0, sig

    def anchor_time(self) -> float | None:
        """The last anchor on the client clock (u → t with the stalls before it, approximately)."""
        if self.anchor is None:
            return None
        u = self.anchor[0]
        return u + (self.det.total_before(u) if self.det is not None else 0.0)


class StallTrackFit(TrackFit):
    """:class:`TrackFit` whose samples are moved forward by the stalls measured after them (the old path
    continues on its polynomial, later), so ``p0`` and the window's old-path model see a stall-free track."""

    def __init__(self, n: int = 6, deg: int = 1, maxlen: int = 24, det: StallDetector | None = None) -> None:
        super().__init__(n, deg, maxlen)
        self.det = det

    def coef(self, drop_last: int = 0):
        if self.det is None or not self.buf:
            return super().coef(drop_last)
        raw = self.buf
        self.buf = deque([(t + self.det.total_after(t), g) for t, g in raw], maxlen=raw.maxlen)
        try:
            return super().coef(drop_last)
        finally:
            self.buf = raw


class StallAwareJPF(JunctionPFController):
    """``jpf`` with the stall-aware clock / fit / window (module docstring).  ``base_sa`` runs the window's base
    as ``lead_sa`` (its detector is shared), ``shift_clock`` / ``shift_fit`` / ``shift_window`` / ``defer`` toggle
    each part, ``stall_kw`` configures the detector, ``lead_sa_kw`` lead_sa's own knobs."""

    def __init__(self, profile: str | None = None, tuned=None, lead_kw: dict | None = None,
                 stall_kw: dict | None = None, lead_sa_kw: dict | None = None, base_sa: bool = True,
                 shift_clock: bool = True, shift_fit: bool = True, shift_window: bool = True, defer: bool = True,
                 gate_stall: bool = True, **kw) -> None:
        super().__init__(profile=profile, tuned=tuned, lead_kw=lead_kw, **kw)
        self.stall_kw = dict(stall_kw or {})
        self.base_sa = bool(base_sa)
        if self.base_sa:
            sa_kw = {"reanchor": True, "max_chain": 1}  # inside jpf the window owns the junctions (NOTES_stall.md)
            sa_kw.update(lead_sa_kw or {})
            self.base = make_lead_sa(profile=profile, tuned=tuned, stall_kw=self.stall_kw, **sa_kw, **(lead_kw or {}))
        self.shift_clock, self.shift_fit = bool(shift_clock), bool(shift_fit)
        self.shift_window, self.defer = bool(shift_window), bool(defer)
        self.gate_stall = bool(gate_stall)
        self.name = "jpf_sa"

    def reset(self, cfg) -> None:
        super().reset(cfg)
        own = getattr(self.base, "stall", None)
        self._own_det = own is None
        self.det = StallDetector(cfg.snapshot_ms_guess, cfg.tick_ms_guess, **self.stall_kw) if own is None else own
        self.clock = StallAwareJunctionClock(self.N, cfg.tick_ms_guess, det=self.det if self.shift_clock else None,
                                             defer=self.defer)
        self.fit = StallTrackFit(self.fit_n, self.fit_deg, det=self.det if self.shift_fit else None)
        self._win_c0 = 0.0
        self._win_applied = 0.0
        self.n_win_shift = 0
        self.n_gate_stall = 0

    def observe(self, t_us: int, gx: int, gy: int, f8: int, f9: int, ex: bool, ey: bool) -> None:
        if self._own_det:
            self.det.observe(t_us / US_PER_MS, gx, gy)
        super().observe(t_us, gx, gy, f8, f9, ex, ey)

    def _lead_junction(self, t: float) -> None:
        """A lead junction detection on a sample that the detector reads as a stall (provisional deficit on the
        newest interval, or a visibly frozen snapshot) is the resumption after a stall, not a junction: no fallback
        window / rescue."""
        det = self.det
        if self.gate_stall and (det.active or (det.n - 1) in det.prov):
            self.n_gate_stall += 1
            return
        super()._lead_junction(t)

    # -- window bookkeeping ------------------------------------------------------------------------------------
    def _enter(self, t: float, pred: dict, mode: str, t_lo: float | None = None, recent: list | None = None) -> None:
        super()._enter(t, pred, mode, t_lo=t_lo, recent=recent)
        if self.win is not None:
            self._win_c0 = self.det.total_before(math.inf)
            self._win_applied = 0.0

    def _sync_window(self) -> None:
        w = self.win
        if w is None or not self.shift_window or self.oracle_timing:
            return
        delta = self.det.total_before(math.inf) - self._win_c0 - self._win_applied
        if abs(delta) < 0.5:
            return
        ev = self.det.all_events()
        onset = max((e.onset_ms for e in ev), default=-math.inf)
        if onset > w.tau_ref:
            t_ref, scale, C, rms = w.fc
            w.fc = (t_ref + delta, scale, C, rms)
            w.tau_ref += delta
        w.set_t0(w.t0 + delta)
        self.win_info["t0_pred"] = float(self.win_info["t0_pred"]) + delta
        self._win_applied += delta
        self.n_win_shift += 1

    def _snapshot(self, tau: float, g: np.ndarray) -> None:
        self._sync_window()
        super()._snapshot(tau, g)

    def command(self, t_us: int) -> tuple[int, int]:
        self._sync_window()
        return super().command(t_us)

    # -- diagnostics ---------------------------------------------------------------------------------------------
    def stall_diagnostics(self) -> dict:
        start = self.clock.anchor_time() if isinstance(self.clock, StallAwareJunctionClock) else None
        if start is None and getattr(self.base, "n_junctions", 0):
            start = self.base.last_junction_t
        d = self.det.diagnostics(start, self.clock.T)
        d["stall_n_win_shift"] = float(self.n_win_shift)
        d["stall_n_gate"] = float(self.n_gate_stall)
        return d

    def diagnostics(self) -> dict:
        d = super().diagnostics()
        d.update(self.stall_diagnostics())
        return d


# ============================================================================================ registry factories
def _lead_tuned(profile: str | None, tuned) -> dict:
    """lead's tuned knobs for ``profile`` (nominal fallback), exactly as ``registry.make('lead', ...)`` merges them."""
    if tuned is None or profile is None:
        return {}
    from chase.classical.registry import load_tuned

    table = tuned if isinstance(tuned, dict) else load_tuned(None if tuned is True else tuned)
    per = table.get("lead", {})
    return dict(per.get(profile) or per.get("nominal", {}) or {})


def make_lead_sa(profile: str | None = None, tuned=None, **kw) -> StallAwareLeadController:
    params = _lead_tuned(profile, tuned)
    params.update(kw)
    return StallAwareLeadController(**params)


def make_jpf_sa(**kw) -> StallAwareJPF:
    return StallAwareJPF(**kw)
