"""B6/S — the structure-exploiting "spline" controller (plans/03, plans/10 A7, chase/classical/INTERFACES.md).

Everything runs on the UI-tick grid.  A distinct green snapshot first seen at client time ``t_vis`` was drawn
at the last UI tick before ``t_vis − ν − R`` (R = snapshot refresh interval, ν the one-way network delay); in
the frame "app time + ν" the sample sits at ``x = t_vis − R̂`` and a command sent at ``t_s`` with round-trip
delay ``d`` is scored at ``x ∈ [t_s + d̂, t_s + d̂ + P_send)``.  The :class:`~chase.classical.estimators.PhaseTracker`
maps such times to global tick numbers from *verified* (time, tick) pairs; the
:class:`~chase.classical.estimators.StructuralFit` (the exact generator inverted, linear in the seeds) verifies
each new snapshot's tick — the residual is 0.3 px at the right tick and v·T px one tick off — and predicts the
whole rest of the path, including the joints and the last tick.  A local polynomial
(:class:`~chase.classical.estimators.PathFit`) is the fallback while a path is too young or when the structural
model does not fit (rms above ``struct_max_rms``: the real app's knot placement is 🟡).

Per packet (``observe``): latency bounds → distinct snapshot? → tick verification (±2 ticks; a stall shows as a
sample matching an earlier tick, a junction as no match) → add the sample, condition the junction posterior
while the new path is young, refit the structural model (with an integer shift search for the first tick of
the path, anchored on the previous path's last tick + 2 when that is known).

Per command (``command``): quantile times of the command's active window
(:func:`~chase.classical.estimators.time_coverage`) → ticks → the green forecast (the structural staircase or
the polynomial, for ticks of the current path; the junction prior/posterior particles
(:class:`~chase.classical.hedge.JunctionPosterior`) beyond its last tick or while the new path has fewer than
``hedge_until`` snapshots) → the integer command maximising the expected number of inside ticks
(:func:`chase.classical.hedge.choose_target`; per-axis closed form when everything is Gaussian), shifted by
Sg − Sb, clipped to the pane box, dithered only when the latency estimator needs a fresh sample.
``hedge="hold"``: the junction prior is "the green stays at the previous end"; ``hedge="mc"``
(:class:`~chase.classical.hedge.HedgeController`): the Monte-Carlo seed prior.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from scipy.special import ndtr

from chase.classical.base import BLUE_SIZE, ControllerConfig
from chase.classical.estimators import (
    US_PER_MS,
    LatencyEstimator,
    PathFit,
    PhaseTracker,
    SegmentCounter,
    SnapshotTracker,
    StructuralFit,
    time_coverage,
)
from chase.sim import bounds

__all__ = ["PaneBox", "SplineController", "load_scoring"]

_SCORING: dict | None = None


def load_scoring() -> dict:
    global _SCORING
    if _SCORING is None:
        from pathlib import Path

        import yaml

        with open(Path(__file__).resolve().parents[2] / "configs" / "spec.yaml") as f:
            _SCORING = yaml.safe_load(f)["scoring"]
    return _SCORING


class PaneBox:
    """Blue clamp box = inset rectangle of the pane; the far edges grow with the observed green extremes."""

    def __init__(self, w_guess: int, h_guess: int, inset: int = 28) -> None:
        self.inset = int(inset)
        self.lo = np.array([inset, inset], np.int64)
        self.hi = np.array([int(w_guess) - inset, int(h_guess) - inset], np.int64)

    def observe(self, gx: int, gy: int) -> None:
        self.hi[0] = max(self.hi[0], gx)
        self.hi[1] = max(self.hi[1], gy)

    def clip(self, xy) -> np.ndarray:
        return np.minimum(np.maximum(np.asarray(xy, np.int64), self.lo), self.hi)

    @property
    def pane(self) -> tuple[int, int]:
        return int(self.hi[0] + self.inset), int(self.hi[1] + self.inset)


class SplineController:
    """See the module docstring.  Knobs (tuned in ``scripts/tune_spline.py``):

    ``window`` polynomial window (knot spans); ``gate_px``/``gate_sigma`` junction gate; ``hedge`` ("hold" |
    "mc"); ``hedge_until`` snapshots of a new path before the polynomial may take over; ``n_cover`` quantile
    times per command; ``extra_delay_ms`` bias on the horizon; ``jitter_ms`` tick jitter folded into the
    forecast std; ``mc_samples``/``mc_horizon`` MC table size; ``cond_sigma_px``/``cond_frac`` posterior
    kernel; ``prep_ticks`` how early before the last tick the hedge prior is built; ``conservative_box``
    integer half-width ceil(2T) − 1 (right under either strictness); ``idle_bias_ms`` where inside the delay
    interval the delay is assumed when the interval cannot be narrowed (phase-locked send schedule);
    ``struct_*`` structural-model settings; ``end_margin_ticks`` how far past a confident last tick a sample is
    attributed to the next path by time alone; ``verify_range``/``stall_ticks`` tick verification ranges;
    ``verify_px`` residual below which a tick counts as identified (teaches the phase tracker).
    """

    name = "spline"

    def __init__(self, hedge: str = "hold", window: float = 1.0, gate_px: float = 6.0, gate_sigma: float = 4.0,
                 hedge_until: int = 3, n_cover: int = 3, extra_delay_ms: float = 0.0, jitter_ms: float = 0.3,
                 send_period_guess_ms: float = 6.5, dither: bool = True, mc_samples: int = 256,
                 mc_horizon: int = 48, cond_sigma_px: float = 3.0, cond_frac: float = 0.15, prep_ticks: int = 40,
                 conservative_box: bool = True, max_degree: int = 3,
                 jx_prior: tuple[float, ...] = (0.7, 0.2, 0.1), mc_seed: int = 0, min_isi_ms: float = 28.0,
                 idle_bias_ms: float = 1.0, structural: bool = True, struct_min: int = 4,
                 struct_max_rms: float = 2.5, struct_sigma_floor: float = 0.6, shift_prior_w: float = 0.3,
                 end_margin_ticks: int = 1, verify_range: int = 3, stall_ticks: int = 8,
                 verify_px: float = 2.0, verify_margin_px: float = 1.5, stall_px: float = 1.0,
                 reverify_every: int = 8, gate_cap_px: float = 40.0, gate_speed: float = 3.0,
                 teach_speed_px: float = 4.0, exact_px: float = 0.6, refit_every: int = 2) -> None:
        self.exact_px = float(exact_px)
        self.refit_every = int(refit_every)
        self.gate_speed = float(gate_speed)
        self.teach_speed_px = float(teach_speed_px)
        self.verify_px = float(verify_px)
        self.stall_px = float(stall_px)
        self.reverify_every = int(reverify_every)
        self.gate_cap_px = float(gate_cap_px)
        self.verify_margin_px = float(verify_margin_px)
        self.hedge_mode = hedge
        self.window = float(window)  # polynomial window in knot spans (≈ 0.06 N snapshots per span)
        self.gate_px = float(gate_px)
        self.gate_sigma = float(gate_sigma)
        self.hedge_until = int(hedge_until)
        self.n_cover = int(n_cover)
        self.extra_delay_ms = float(extra_delay_ms)
        self.jitter_ms = float(jitter_ms)
        self.send_period_guess = float(send_period_guess_ms)
        self.dither = bool(dither)
        self.mc_samples = int(mc_samples)
        self.mc_horizon = int(mc_horizon)
        self.cond_sigma_px = float(cond_sigma_px)
        self.cond_frac = float(cond_frac)
        self.prep_ticks = int(prep_ticks)
        self.conservative_box = bool(conservative_box)
        self.max_degree = int(max_degree)
        self.jx_prior = tuple(float(v) for v in jx_prior)
        self.mc_seed = int(mc_seed)
        self.min_isi_ms = float(min_isi_ms)
        self.idle_bias_ms = float(idle_bias_ms)
        self.structural = bool(structural)
        self.struct_min = int(struct_min)
        self.struct_max_rms = float(struct_max_rms)
        self.struct_sigma_floor = float(struct_sigma_floor)
        self.shift_prior_w = float(shift_prior_w)
        self.end_margin_ticks = int(end_margin_ticks)
        self.verify_range = int(verify_range)
        self.stall_ticks = int(stall_ticks)
        self.cfg: ControllerConfig | None = None
        self.tables = None
        self.reset(ControllerConfig(speed=200, size=50.0))

    # ------------------------------------------------------------------------------------ protocol
    def reset(self, cfg: ControllerConfig) -> None:
        self.cfg = cfg
        self.sg = int(cfg.sg)
        self.off = self.sg - BLUE_SIZE
        self.two_t = 2.0 * float(bounds.tolerance(cfg.speed, cfg.size, load_scoring()))
        self.half = (math.ceil(self.two_t) - 0.5) if self.conservative_box else (math.floor(self.two_t) + 0.5)
        self.half = max(self.half, 0.5)
        self.N = int(cfg.speed)
        self.n_end = 3 * self.N - 2
        self.snap = SnapshotTracker(cfg.snapshot_ms_guess, self.min_isi_ms)
        self.phase = PhaseTracker(cfg.tick_ms_guess, jitter_ms=self.jitter_ms)
        self.fit = PathFit(self._window_samples(), max_degree=self.max_degree)
        self.lat = LatencyEstimator(obs_mode=cfg.obs_mode, dither=self.dither)
        jx_mean = 1.0 + sum(i * p for i, p in enumerate(self.jx_prior)) / max(sum(self.jx_prior), 1e-9)
        self.nseg = SegmentCounter(self.N, cfg.tick_ms_guess, jx=jx_mean)
        self.pane = PaneBox(cfg.pane_w_guess, cfg.pane_h_guess)
        self.sfit = StructuralFit(self.N, cfg.pane_w_guess, cfg.pane_h_guess,
                                  max_rms=self.struct_max_rms) if self.structural else None
        self.struct_ok = False
        self.n_struct_ok = 0
        self.n_struct_bad = 0
        if self.hedge_mode == "mc" and self.tables is None:
            from chase.classical.hedge import HedgeTables

            self.tables = HedgeTables(self.mc_samples, self.mc_horizon, seed=self.mc_seed)
        self.seg_t: list[int] = []  # global ticks of the current path's samples
        self.seg_g: list[np.ndarray] = []
        self.seg_x: list[float] = []  # their curve-frame times (nan when not from the packet stream)
        self.g_end_locked: int | None = None  # last tick of the current path, once the alignment was locked
        self.n_reverified = 0
        self.n_boundary_fixed = 0
        self.g_first: int | None = None  # global tick that drew path index 1 (estimate)
        self.hyp_range: tuple[int, int] = (0, 0)  # plausible range of that tick (from the junction posterior)
        self.g_end_prev: int | None = None  # confident last tick of the previous path
        self.p0_pred: np.ndarray | None = None
        self.p0_sigma = 20.0
        self._started_logged = False
        self.pre = None  # prior posterior prepared before the last tick
        self.post = None  # posterior after a junction, while the new path is young
        self.path_log: list[tuple[float, float]] = []  # (t_first, t_last) per path, ms, for diagnostics
        self.green = np.zeros(2, np.int64)
        self.cmd_times: deque[float] = deque(maxlen=9)
        self.n_packets = 0
        self.n_commands = 0
        self.n_junctions = 0
        self.n_slips = 0
        self.n_model_miss = 0
        self.fc_err = 2.0  # EWMA of the one-snapshot-ahead forecast error of the structural model (px)
        self.n_paths = 0
        self.last = {"pred_x": 0.0, "pred_y": 0.0, "sigma_x": 0.0, "sigma_y": 0.0, "base_x": 0, "base_y": 0,
                     "cmd_x": 0, "cmd_y": 0, "seq": -1, "horizon_ms": 0.0, "mode": 0, "junction_age_ticks": -1,
                     "p_inside": 0.0, "d_used_ms": 0.0}

    def observe(self, t_us: int, gx: int, gy: int, f8: int, f9: int, ex: bool, ey: bool) -> None:
        t = t_us / US_PER_MS
        self.n_packets += 1
        self.green[:] = (int(gx), int(gy))
        self.pane.observe(int(gx), int(gy))
        self.lat.observe(t, gx, gy, f8, f9)
        s = self.snap.observe(t, gx, gy)
        if s is not None:
            self._ingest(s[0], np.asarray(s[1], float))

    # ------------------------------------------------------------------------------------ helpers
    @property
    def T(self) -> float:
        return self.phase.T

    def _window_samples(self) -> int:
        """Polynomial window in snapshots: ``window`` knot spans of 3N/7 ticks (10 control points, 7 spans)."""
        span = 3.0 * self.N * self.T / (7.0 * self.snap.refresh_ms)
        return int(min(max(round(self.window * span), 5), 40))

    @property
    def g_end(self) -> int | None:
        return None if self.g_first is None else self.g_first + self.n_end - 1

    @property
    def confident(self) -> bool:
        return self.struct_ok and self.fit.count >= 12

    def _n_of(self, g) -> np.ndarray:
        """Global tick(s) → path index of the current path."""
        return np.asarray(g, float) - (self.g_first if self.g_first is not None else 0) + 1.0

    def _predict_ticks(self, gs) -> tuple[np.ndarray, np.ndarray]:
        """Green forecast (mean, std) at (possibly fractional) global ticks from the active model."""
        gs = np.atleast_1d(np.asarray(gs, float))
        if self.struct_ok:
            mu = self.sfit.predict_index(np.floor(self._n_of(gs)))
            return mu, np.full_like(mu, max(self.sfit.rms, self.struct_sigma_floor))
        return self.fit.predict(gs)

    def _speed(self) -> np.ndarray:
        """|velocity| px per tick at the last sample."""
        if self.struct_ok:
            return np.abs(self.sfit.velocity_index(float(self._n_of(self.fit.n_last)[()])))
        return np.abs(self.fit.v_hat())

    # ------------------------------------------------------------------------------------ samples
    def _ingest(self, t_vis: float, g: np.ndarray) -> None:
        x = t_vis - self.snap.refresh_ms
        if not self.phase.started:
            self._add_sample(self.phase.start(x), g, x)
            return
        gt_pred = self.phase.predict_int(x)
        fit = self.fit
        if fit.count < 3:  # no usable extrapolation yet: accept the timing prediction (unverified)
            self._add_sample(gt_pred, g, x)
            return
        if self.struct_ok:
            # the tick from the clock is authoritative: a young model's forecast miss along the motion looks
            # exactly like a one-tick phase error locally, so single samples never move the clock.  Only an
            # exact match at an earlier tick (a UI stall) overrides; consistent drifts are caught by the
            # periodic re-verification pass (_reverify).
            lo = -self.stall_ticks if self.confident else -self.verify_range
            cands = gt_pred + np.arange(lo, self.verify_range + 1)
            mu, _sig = self._predict_ticks(cands)
            r = np.abs(mu - g[None, :]).max(axis=1)
            near = np.abs(cands - gt_pred) <= self.verify_range
            k0 = int(np.flatnonzero(cands == gt_pred)[0])
            speed = float(np.hypot(*self._speed()))  # px per tick
            gate = max(self.gate_px, self.gate_sigma * self.fc_err, self.gate_speed * speed)
            gt, r_best, teach = gt_pred, float(r[k0]), False
            if r_best <= self.verify_px and speed >= self.teach_speed_px:
                others = np.delete(r, k0)
                margin = max(self.verify_margin_px, 0.5 * speed)
                teach = others.size == 0 or float(others.min()) - r_best >= margin
            elif r_best > gate:
                far = np.where(near, np.inf, r)
                j = int(np.argmin(far))
                if far[j] <= self.stall_px:  # an exact match at an earlier tick: the UI paused
                    gt, r_best, teach = int(cands[j]), float(far[j]), True
                    self.n_slips += 1
            if self.confident:
                # the model knows the last tick: junctions are decided by time alone; a large residual before
                # that is a forecast miss (or a stall), never a junction
                if gt_pred > self.g_end + self.end_margin_ticks and r_best > 0.5 * gate:
                    self._junction(g, gt_pred)
                    return
                if r_best > gate:
                    self.n_model_miss += 1
            elif r_best > gate:
                self._junction(g, gt_pred)
                return
            self.fc_err = 0.7 * self.fc_err + 0.3 * min(r_best, 3.0 * gate)
            if teach and self.confident:
                # unambiguous against a model whose alignment is locked (no more shift search): it may teach the
                # clock.  Before the lock a re-alignment would move the frame of the "verified" ticks.
                self.phase.add(x, gt)
        else:
            if self.g_end_locked is not None and gt_pred > self.g_end_locked + self.end_margin_ticks:
                self._junction(g, gt_pred)  # the end was locked before the model degraded: by time alone
                return
            mu, sig = fit.predict([gt_pred])
            r = float(np.abs(g - mu[0]).max())
            speed = float(np.abs(fit.v_hat()).max())
            gate = min(max(self.gate_px, self.gate_sigma * float(sig.max())) + speed, self.gate_cap_px)
            if fit.count < 5:
                gate *= 3.0
            gt = gt_pred
            if r > gate:
                if fit.count >= 5:  # a stall? the sample lies on the curve, at an earlier tick
                    grid = np.arange(max(fit.n_last, gt_pred - self.stall_ticks), gt_pred + 1)
                    mu_g, _ = fit.predict(grid)
                    rr = np.abs(mu_g - g[None, :]).max(axis=1)
                    j = int(np.argmin(rr))
                    if rr[j] <= 2.0 and gt_pred - grid[j] >= 1:
                        self.n_slips += 1
                        gt = int(grid[j])
                        self._add_sample(gt, g, x)
                        return
                self._junction(g, gt_pred)
                return
        self._add_sample(gt, g)

    def _clipped(self, g: np.ndarray) -> bool:
        return bool(np.any(g <= self.pane.lo))

    def _add_sample(self, gt: int, g: np.ndarray, x: float | None = None) -> None:
        if self._clipped(g) and self.n_paths == 0:
            return  # the first path starts at (0,0) and is clipped: not on the smooth curve
        if self.n_paths == 0 and not self.seg_t and self.post is None:
            # cold start: the very first path starts at (0, 0); its first tick was up to ~44 ticks ago
            hyps = gt - np.arange(44, -1, -1)
            self.p0_pred = np.zeros(2, np.int64)
            self.p0_sigma = 1.0
            self.post = self._make_posterior(hyps, self._prior(hyps, None), np.zeros(2))
            self.g_first = int(self.post.h_mode)
            self.hyp_range = (int(hyps.min()), int(hyps.max()))
        self.seg_t.append(int(gt))
        self.seg_g.append(g)
        self.seg_x.append(float("nan") if x is None else float(x))
        self.fit.add(gt, g)
        if self.post is not None:
            self.post.condition(gt, g)
            self.g_first = int(self.post.h_mode)
        if self.confident and self.fit.count % self.refit_every:
            self._fix_boundary_sample()  # the model is exact: no refit needed on every snapshot
        else:
            self._refit_structural()
        if self.confident:
            self.g_end_locked = self.g_end
            if self.fit.count % self.reverify_every == 0:
                self._reverify()
        if self.post is not None and (self.fit.count >= self.hedge_until or self.struct_ok):
            if not self.struct_ok:
                self.g_first = self._start_estimate()
            self._freeze_start()
            self.post = None
        if self.struct_ok and not self._started_logged:
            self._freeze_start()
        if self.g_end is not None and self.pre is None and gt >= self.g_end - self.prep_ticks:
            self._prepare_hedge()

    def _fix_boundary_sample(self) -> None:
        """A snapshot taken within a fraction of a tick of a tick edge can be stored one tick off (R/T is not an
        integer, so ~10 % of the samples sit near an edge).  If a neighbouring tick matches the exact model to
        ``exact_px`` while the stored tick misses by far more than the rms, re-store it for the model only —
        the clock is not touched (a young model's forecast miss cannot pass an exactness test)."""
        gt = self.seg_t[-1]
        g = self.seg_g[-1]
        cands = gt + np.array([-1, 0, 1])
        mu, _ = self._predict_ticks(cands)
        r = np.abs(mu - g[None, :]).max(axis=1)
        if r[1] > max(3.0 * self.sfit.rms, 1.5):
            j = int(np.argmin(r))
            if j != 1 and r[j] <= self.exact_px:
                self.seg_t[-1] = int(cands[j])
                self.n_boundary_fixed += 1
                self.fit.ns[-1] = int(cands[j])
                self.fit._refit()

    def _reverify(self) -> None:
        """Consistent phase drift check: if most of the last ``reverify_every`` samples fit the model better at
        the same shifted tick, shift them (and teach the clock); single outliers never move anything."""
        k = self.reverify_every
        speed = float(np.hypot(*self._speed()))
        if speed < self.teach_speed_px:
            return  # ticks are not discriminable at this speed
        margin = max(self.verify_margin_px, 0.5 * speed)
        ts = np.asarray(self.seg_t[-k:], float)
        gs = np.asarray(self.seg_g[-k:])
        votes: dict[int, int] = {}
        for t, g in zip(ts, gs):
            cands = t + np.arange(-self.verify_range, self.verify_range + 1)
            mu, _ = self._predict_ticks(cands)
            r = np.abs(mu - g[None, :]).max(axis=1)
            i = int(np.argmin(r))
            d = int(cands[i] - t)
            if d != 0 and r[i] <= self.verify_px and np.delete(r, i).min() - r[i] >= margin:
                votes[d] = votes.get(d, 0) + 1
        if not votes:
            return
        d, n = max(votes.items(), key=lambda kv: kv[1])
        if n < 0.75 * k:
            return
        self.n_reverified += 1
        for j in range(len(self.seg_t) - k, len(self.seg_t)):
            self.seg_t[j] += d
            if not math.isnan(self.seg_x[j]):
                self.phase.add(self.seg_x[j], self.seg_t[j])
        self.fit = PathFit(self._window_samples(), max_degree=self.max_degree)
        for t, g in zip(self.seg_t, self.seg_g):
            self.fit.add(t, g)
        self._refit_structural()

    def _refit_structural(self) -> None:
        if self.sfit is None or self.fit.count < self.struct_min:
            return
        first_path = self.n_paths == 0
        if first_path:
            p0, sig0 = np.zeros(2), 1.0  # the very first path starts at Last Position = (0, 0)
        else:
            p0 = (self.p0_pred if self.p0_pred is not None else np.rint(self.seg_g[0])).astype(float)
            sig0 = self.p0_sigma
        n0 = self.sfit.n_fits
        if n0 == 0 or not self.sfit.ok:
            # the whole hypothesis range for the first tick (shift d ⇒ first tick = g_first − d), plus slack
            lo, hi = self.hyp_range
            shifts = range(self.g_first - hi - 2, self.g_first - lo + 3)
        elif self.fit.count < 12 and self.sfit.rms > 1.0:
            shifts = range(-4, 5)
        elif self.fit.count < 12:
            shifts = (-1, 0, 1)
        else:
            shifts = (0,)
        prior = None
        if self.g_end_prev is not None:
            prior = self.g_first - (self.g_end_prev + 2)  # shift at which the first tick = previous end + 2
        ns = np.asarray(self.seg_t, float) - self.g_first + 1.0
        ok = self.sfit.fit(ns, self.seg_g, p0, sig0, shifts=shifts, shift_prior=prior,
                           shift_prior_w=self.shift_prior_w)
        if self.sfit.shift:
            self.g_first -= self.sfit.shift  # indices were shifted by +d ⇒ the first tick is d earlier
        self.struct_ok = ok
        if ok:
            self.n_struct_ok += 1
        else:
            self.n_struct_bad += 1

    def _start_estimate(self) -> int:
        """First tick of the young path for the hold prior: back-extrapolate the first samples to p0."""
        post = self.post
        if post is None or post.rel is not None or self.fit.count < 2:
            return self.g_first
        v = self.fit.v_hat()
        speed = float(np.hypot(v[0], v[1]))
        g0 = self.seg_g[0]
        dist = float(np.hypot(*(g0 - post.p0)))
        h = self.seg_t[0] - (dist / speed if speed > 1e-6 else 0.0)
        return round(min(max(h, post.hyps.min()), post.hyps.max()))

    def _freeze_start(self) -> None:
        """Record the path's first tick once (period estimate for N̂/T̂ diagnostics, log)."""
        if self._started_logged or self.g_first is None:
            return
        self._started_logged = True
        t_first = float(self.phase.time_of(self.g_first))
        self.nseg.path_started(t_first)
        self.path_log.append((t_first, float(self.phase.time_of(self.g_end))))

    # ------------------------------------------------------------------------------------ junctions
    def _prior(self, hyps: np.ndarray, centre: int | None) -> np.ndarray:
        if centre is None:
            return np.ones(len(hyps)) / len(hyps)
        jx = np.asarray(self.jx_prior)
        p = np.full(len(hyps), 0.02)
        for i, h in enumerate(hyps):
            j = round(h - centre)  # 0 → jx = 1
            if 0 <= j < len(jx):
                p[i] += jx[j]
        return p / p.sum()

    def _make_posterior(self, hyps: np.ndarray, prior: np.ndarray, p0: np.ndarray):
        from chase.classical.hedge import JunctionPosterior

        rel = None
        if self.hedge_mode == "mc" and self.tables is not None:
            w, h = self.pane.pane
            rel = self.tables.get(self.N, p0, w, h)
        return JunctionPosterior(hyps, prior, p0, rel, 1.0, self.cond_sigma_px, self.cond_frac)

    def _end_point(self) -> tuple[np.ndarray, float]:
        """Predicted last drawn point of the current path and the prior std to use for it as the next p0."""
        if self.struct_ok:
            p = self.sfit.predict_index([self.n_end])[0]
            return self.pane.clip(np.rint(p)), (3.0 if self.fit.count >= 12 else 8.0)
        if self.fit.count >= 2 and self.g_end is not None and abs(self.g_end - self.fit.n_last) <= 20:
            mu, _ = self.fit.predict([self.g_end])
            return self.pane.clip(np.rint(mu[0])), 20.0
        return self.pane.clip(np.rint(self.fit.g_last)), 40.0

    def _prepare_hedge(self) -> None:
        """Before the last tick: p0 = the predicted end point, prior over the first tick of the next path."""
        if self.g_end is None:
            return
        self.p0_pred, self.p0_sigma = self._end_point()
        hyps = self.g_end + np.arange(0, 7)
        self.pre = self._make_posterior(hyps, self._prior(hyps, self.g_end + 2), self.p0_pred.astype(float))

    def _junction(self, g: np.ndarray, gt: int) -> None:
        self.n_junctions += 1
        self.n_paths += 1
        old = self.fit
        if self.pre is not None and self.g_end is not None and abs(gt - self.g_end) <= 30:
            post = self.pre
        else:
            lo = old.n_last + 2
            hi = max(gt, lo)
            hyps = np.arange(max(lo, hi - 15), hi + 1)
            self.p0_pred, self.p0_sigma = self._end_point()
            post = self._make_posterior(hyps, self._prior(hyps, None), self.p0_pred.astype(float))
        self.g_end_prev = self.g_end if self.confident else None
        self.post = post
        self.pre = None
        self.fit = PathFit(self._window_samples(), max_degree=self.max_degree)
        self.seg_t, self.seg_g, self.seg_x = [], [], []
        self.g_end_locked = None
        self.fc_err = 2.0
        self.g_first = int(post.h_mode)
        self.hyp_range = (int(post.hyps.min()), int(post.hyps.max()))
        self._started_logged = False
        if self.sfit is not None:
            self.sfit.reset()
        self.struct_ok = False
        self._add_sample(gt, g)

    # ------------------------------------------------------------------------------------ commands
    def _send_period(self) -> float:
        if len(self.cmd_times) < 3:
            return self.send_period_guess
        d = np.diff(np.asarray(self.cmd_times))
        return float(np.clip(np.median(d), 2.0, 40.0))

    @staticmethod
    def _hedge_terms(post, gs, ws):
        return [(float(w), *post.points(float(g))) for g, w in zip(gs, ws)]

    def command(self, t_us: int) -> tuple[int, int]:
        t = t_us / US_PER_MS
        self.cmd_times.append(t)
        self.n_commands += 1
        mode = 0
        p_inside = 0.0
        age = -1
        sig_rep = np.zeros(2)
        horizon = 0.0
        d_used = self.lat.d_hat
        if not self.phase.started or (self.fit.count == 0 and self.post is None):
            c = self.green.astype(np.int64).copy()
            mu = c.astype(float)
        else:
            d_lo, d_hi = self.lat.d_lo, self.lat.d_hi
            if d_hi - d_lo > 2.0 * self.idle_bias_ms:
                # phase-locked send schedule: the bounds stay a packet period apart; the RX loop is idle at
                # our send rate (floor 5 ms < send period), so the delay sits just above the lower bound
                d_hi = d_lo + 2.0 * self.idle_bias_ms
            d_lo += self.extra_delay_ms
            d_hi += self.extra_delay_ms
            d_used = 0.5 * (d_lo + d_hi)
            times, ws, sig_d = time_coverage(t, d_lo, d_hi, self._send_period(), self.n_cover)
            gs = self.phase.predict(times)  # continuous ticks
            gi = np.floor(gs)
            horizon = float(gi[len(gi) // 2] - self.fit.n_last) * self.T if self.fit.count else 0.0
            gauss, mc = [], []
            if self.post is not None and not self.struct_ok:
                mode = 2
                mc = self._hedge_terms(self.post, gi, ws)
                age = int(gi[0] - self.post.h_mode)
            else:
                g_end = self.g_end
                in_path = gs if g_end is None else gs[gi <= g_end + 1]
                beyond = np.zeros(0) if g_end is None else gi[gi > g_end + 1]
                if in_path.size:
                    mu_a, sig_a = self._predict_ticks(in_path)
                    v = self._speed()  # px per tick
                    k_ahead = np.maximum(in_path - self.fit.n_last, 0.0)
                    for w, mu_m, s_m, k in zip(ws[: in_path.size], mu_a, sig_a, k_ahead):
                        s_t = math.sqrt((sig_d / self.T) ** 2 + (self.phase.sigma_ms / self.T) ** 2
                                        + (self.jitter_ms / self.T) ** 2 * k) + (0.0 if self.struct_ok else 0.3)
                        gauss.append((float(w), mu_m, np.sqrt(s_m**2 + (v * s_t) ** 2)))
                    sig_rep = gauss[-1][2]
                if beyond.size:
                    mode = 1
                    if self.pre is None:
                        self._prepare_hedge()
                    if self.pre is not None:
                        mc = self._hedge_terms(self.pre, beyond, ws[in_path.size:])
                    else:
                        p0 = self.p0_pred if self.p0_pred is not None else np.rint(self.fit.g_last)
                        for w in ws[in_path.size:]:
                            gauss.append((float(w), p0.astype(float), np.full(2, 8.0)))
                if self.g_first is not None:
                    age = int(gi[0] - self.g_first)
            if mc:
                from chase.classical.hedge import choose_target

                c, p_inside = choose_target(mc, gauss, self.half)
                mu = c.astype(float)
            else:
                c, p_inside, mu = self._gauss_target(gauss)
        cmd = self.pane.clip(c + self.off)
        seq, x, y = self.lat.record_command(t, int(cmd[0]), int(cmd[1]))
        self.last = {"pred_x": float(mu[0]), "pred_y": float(mu[1]), "sigma_x": float(sig_rep[0]),
                     "sigma_y": float(sig_rep[1]), "base_x": int(c[0]), "base_y": int(c[1]), "cmd_x": int(x),
                     "cmd_y": int(y), "seq": int(seq), "horizon_ms": horizon, "mode": mode,
                     "junction_age_ticks": age, "p_inside": float(p_inside), "d_used_ms": d_used}
        return int(x), int(y)

    def _gauss_target(self, gauss) -> tuple[np.ndarray, float, np.ndarray]:
        """Separable per-axis maximisation of Σ_m w_m P(inside) for Gaussian forecasts."""
        if not gauss:
            c = self.green.astype(np.int64).copy()
            return c, 0.0, c.astype(float)
        W = np.array([g[0] for g in gauss])
        MU = np.array([g[1] for g in gauss])
        SG = np.maximum(np.array([g[2] for g in gauss]), 1e-3)
        mix = (W[:, None] * MU).sum(axis=0) / max(W.sum(), 1e-9)
        c = np.empty(2, np.int64)
        score = 1.0
        for ax in range(2):
            lo = math.floor(MU[:, ax].min()) - 2
            hi = math.ceil(MU[:, ax].max()) + 2
            cand = np.arange(lo, hi + 1, dtype=float)
            p = ndtr((cand[:, None] + self.half - MU[None, :, ax]) / SG[None, :, ax]) - ndtr(
                (cand[:, None] - self.half - MU[None, :, ax]) / SG[None, :, ax])
            s = p @ W
            i = int(np.argmax(s))
            c[ax] = int(cand[i])
            score = min(score, float(s[i] / max(W.sum(), 1e-9)))
        return c, score, mix

    # ------------------------------------------------------------------------------------ diagnostics
    def diagnostics(self) -> dict:
        d = dict(self.last)
        d.update(self.lat.diagnostics())
        d.update(self.phase.diagnostics())
        v = self._speed() if self.fit.count else np.zeros(2)
        d.update({"n_hat": self.nseg.n_hat, "period_ms_hat": self.nseg.period_ms,
                  "refresh_ms_hat": self.snap.refresh_ms, "n_snapshots": self.snap.n_snapshots,
                  "n_fit_samples": self.fit.count, "fit_degree": self.fit.deg, "v_hat_x": float(v[0]),
                  "v_hat_y": float(v[1]), "n_junctions": self.n_junctions, "n_slips": self.n_slips,
                  "n_model_miss": self.n_model_miss, "fc_err_px": self.fc_err, "n_reverified": self.n_reverified,
                  "n_boundary_fixed": self.n_boundary_fixed,
                  "n_packets": self.n_packets, "n_commands": self.n_commands, "two_t": self.two_t, "sg": self.sg,
                  "t_end_pred": -1.0 if self.g_end is None else float(self.phase.time_of(self.g_end)),
                  "t_first_est": -1.0 if self.g_first is None else float(self.phase.time_of(self.g_first)),
                  "struct_ok": float(self.struct_ok), "n_struct_ok": self.n_struct_ok,
                  "n_struct_bad": self.n_struct_bad,
                  "struct_rms": -1.0 if self.sfit is None else self.sfit.rms,
                  "mc_tables_built": 0 if self.tables is None else self.tables.n_built,
                  "mc_build_ms": 0.0 if self.tables is None else self.tables.build_ms})
        return d
