"""The deployable junction particle filter ``jpf`` (chase/classical/junction_pf.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from chase.analysis.particles import sample_prior_seeds
from chase.classical import registry
from chase.classical.base import Controller, ControllerConfig
from chase.classical.junction_pf import (
    JunctionClock,
    JunctionPFController,
    TrackFit,
    best_target,
    get_table,
)
from chase.sim.core import MS, VecTwin, load_spec
from chase.sim.timing import load_profiles

ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------ junction clock
def _feed(clock: JunctionClock, starts, noise=None) -> list[bool]:
    return [clock.add_start(t + (0.0 if noise is None else float(noise[i]))) for i, t in enumerate(starts)]


def test_clock_learns_the_period_and_predicts_the_next_junction():
    rng = np.random.default_rng(0)
    N, T = 200, 5.5
    P = (3 * N - 1) * T
    starts = 1000.0 + P * np.arange(10) + np.cumsum(rng.normal(0, 6.0, 10))  # phase random walk
    clock = JunctionClock(N, tick_ms=T)
    assert clock.predict(0.0) is None  # nothing measured yet: no predicted window
    acc = _feed(clock, starts[:8])
    assert all(acc[1:])  # the first spacing agrees with the believed-Speed prior
    assert clock.measured and abs(clock.P - P) < 15.0 and abs(clock.T - T) < 0.03
    t0, sig = clock.predict(starts[7] + 10.0)
    assert abs(t0 - starts[8]) < 3.0 * sig and 3.0 < sig < 40.0
    # a junk anchor (a window opened on a false alarm mid-path) is rejected and does not move the anchor
    assert not clock.add_start(starts[7] + 0.5 * P)
    assert clock.anchor[0] == pytest.approx(starts[7])
    # a missed junction: the prediction extrapolates by whole periods with a wider spread
    t2, sig2 = clock.predict(starts[8] + 0.6 * P)
    assert abs(t2 - starts[9]) < 40.0 and sig2 > sig


def test_clock_measures_an_unknown_tick_period_and_recovers_when_lost():
    N, T = 100, 7.3  # harsh: the tick period differs from the 5.5 ms guess
    P = (3 * N - 1) * T
    starts = 500.0 + P * np.arange(8)
    clock = JunctionClock(N, tick_ms=5.5)
    acc = _feed(clock, [starts[0], starts[1]])
    assert not any(acc)  # one spacing, 33 % off the prior: not trusted yet
    assert clock.add_start(starts[2])  # two agreeing spacings
    assert abs(clock.T - T) < 0.05
    # the clock loses two junctions; the next confirmed one is accepted again despite the prediction gate
    assert clock.plausible(starts[5] + 3.0) and clock.add_start(starts[5] + 3.0)
    t0, _sig = clock.predict(starts[5] + 50.0)
    assert abs(t0 - starts[6]) < 10.0


def test_clock_errors_set_the_prior_spread():
    N, T = 200, 5.5
    P = (3 * N - 1) * T
    clock = JunctionClock(N, tick_ms=T)
    _feed(clock, [0.0, P])
    s0 = clock.sigma()
    rng = np.random.default_rng(1)
    t = P
    for _ in range(8):
        t_pred = clock.predict(t + 1.0)[0]
        t = t_pred + rng.normal(0.0, 45.0)
        clock.add_start(t, predicted=t_pred)
    assert clock.sigma() > 1.3 * s0  # larger realised errors than the prior → a wider window


# ------------------------------------------------------------------------------------------ pieces
def test_trackfit_extrapolates_a_straight_run():
    f = TrackFit(n=4, deg=1)
    for k in range(6):
        f.add(10.0 * k, (100.0 + 3.0 * k, 50.0 - 1.0 * k))
    fc = f.coef()
    g = TrackFit.evaluate(fc, np.array([60.0, 80.0]))
    assert np.allclose(g, [[118.0, 44.0], [124.0, 42.0]])


def test_best_target_covers_the_mass():
    rng = np.random.default_rng(2)
    X = np.concatenate([rng.normal(300, 3, 700), rng.normal(420, 3, 300)])
    Y = rng.normal(200, 3, 1000)
    W = np.full(1000, 1e-3)
    c, p = best_target(X, Y, W, 20, np.array([0.0, 0.0]), np.array([1500.0, 1100.0]))
    assert abs(c[0] - 300) <= 12 and abs(c[1] - 200) <= 6 and p > 0.65


def test_start_point_weights_shift_the_replica_linearly():
    tab = get_table(100, 48)
    seeds = sample_prior_seeds(np.random.default_rng(3), (700.0, 500.0), 64, 1520, 1170)
    h = tab.weights(seeds)
    base = tab.first_points(seeds)
    moved = seeds.copy()
    moved[:, 0] += np.array([4.0, -3.0])
    exact = tab.first_points(moved)
    lin = base + h[..., 0:1] * np.array([4.0, -3.0])
    # the fractions f0, f1 move with p0 too (a first-order term the scalar shift ignores): ≤ ~20 % of the shift
    assert np.abs(exact - lin).max() < 0.2 * 5.0
    assert np.allclose(h[:, 0, 0], 1.0, atol=0.2)  # the first tick is dominated by p0


# ------------------------------------------------------------------------------------------ closed loop
class _TruthTwin(VecTwin):
    def _alloc(self) -> None:
        super()._alloc()
        self.path_start: dict[int, float] = {}
        self.path_p0: dict[int, tuple[int, int]] = {}
        self.flags: list[tuple[int, int, bool]] = []

    def _new_path(self, b: int, first: bool = False) -> None:
        self.path_p0[int(self.path_id[b])] = (int(self.last_pos[b, 0]), int(self.last_pos[b, 1]))
        super()._new_path(b, first)

    def _ui_tick(self, e) -> None:
        pid0, tk0, t = int(self.path_id[0]), int(self.ticks[0]), int(self.t_ui[0])
        super()._ui_tick(e)
        if int(self.path_id[0]) == pid0 and int(self.ticks[0]) == tk0 + 1:
            if tk0 == 0:
                self.path_start[pid0] = t / MS
            self.flags.append((pid0, tk0, bool(self.ex[0] | self.ey[0])))


def _run(name: str, profile: str, speed: int, size: float, n_paths: int, seed: int = 7, **kw):
    """The eval_grid clock loop (5.5 ms, in-flight guard 1) on a truth-recording twin."""
    spec = load_spec(ROOT / "configs" / "spec.yaml")
    prof = load_profiles(ROOT / "configs" / "sim_profiles.yaml")[profile]
    tw = _TruthTwin(1, spec, prof, seed, speed=speed, size=size)
    cfg = ControllerConfig(speed=speed, size=size, obs_mode="abs_diff")
    ctrl = registry.make(name, profile=profile, tuned=True, **kw)
    ctrl.reset(cfg)
    t_cmd, t_last = None, -(10 ** 12)
    while int(tw.path_id[0]) < n_paths:
        if t_cmd is None:
            p = tw.next_packet()
            ctrl.observe(int(p.t_us[0]), int(p.gx[0]), int(p.gy[0]), int(p.f8[0]), int(p.f9[0]), bool(p.ex[0]),
                         bool(p.ey[0]))
            t_cmd = int(p.t_us[0]) + 300
        tw.advance_to(np.array([t_cmd], np.int64))
        while tw.pq_count[0] > 0 and tw.pq_t[0, tw.pq_head[0]] <= t_cmd:
            p = tw.next_packet()
            ctrl.observe(int(p.t_us[0]), int(p.gx[0]), int(p.gy[0]), int(p.f8[0]), int(p.f9[0]), bool(p.ex[0]),
                         bool(p.ey[0]))
        if ctrl.delay.inflight <= 1 or t_cmd - t_last >= 20 * MS:
            x, y = ctrl.command(t_cmd)
            tw.send_command(x, y, np.array([t_cmd], np.int64))
            t_last = t_cmd
        tw.drain_applied_log()
        t_cmd += round(5.5 * MS)
    return tw, ctrl


@pytest.fixture(scope="module")
def ideal_run():
    return _run("jpf", "ideal", 200, 50.0, n_paths=7)


def test_registry_builds_both_variants():
    for name in ("jpf", "jpf_oracle_timing"):
        c = registry.make(name, profile="nominal", tuned=True)
        assert isinstance(c, Controller) and isinstance(c, JunctionPFController) and c.name == name
    assert c.oracle_timing
    assert {"jpf", "jpf_oracle_timing"} <= set(registry.available())
    assert "lead" in registry.available() and registry.make("lead").name == "lead"  # existing names kept


def test_windows_estimate_junction_time_and_p0_in_ideal(ideal_run):
    tw, ctrl = ideal_run
    log = [r for r in ctrl.junction_log if r["mode"] == "pred"]
    assert len(log) >= 3  # the clock is measured after two fallback junctions, then windows are predicted
    T = 5.5
    t0_err, p0_prior, p0_post = [], [], []
    for r in ctrl.junction_log:
        pid = min(tw.path_start, key=lambda p: abs(tw.path_start[p] - r["t0_post"]))
        true_p0 = np.asarray(tw.path_p0[pid], float)
        t0_err.append(abs(r["t0_post"] - tw.path_start[pid]) / T)
        p0_post.append(np.hypot(*(r["p0_post"] - true_p0)))
        if r["mode"] == "pred":
            p0_prior.append(np.hypot(*(r["p0_pred"] - true_p0)))
    assert np.median(t0_err) < 2.0  # posterior junction tick
    assert np.median(p0_post) < 6.0  # p0 after the first post-junction snapshots
    assert np.median(p0_prior) < 30.0  # extrapolated ~13 ticks ahead of the newest snapshot
    for r in log:
        assert abs(r["t0_pred"] - r["t0_post"]) < 4.0 * r["sigma"] + 2 * T


def test_full_paths_with_junctions_beat_lead_in_the_window_within_budget(ideal_run):
    tw, ctrl = ideal_run
    fl = np.array(tw.flags, dtype=[("pid", int), ("k", int), ("f", bool)])
    win = [fl["f"][(fl["pid"] == p) & (fl["k"] < 40)].sum() for p in range(3, 7)]
    assert np.mean(win) < 6.0  # lead: ≈ 10 misses per junction in ticks 0–39 at (200, 50)
    assert ctrl.n_windows >= 5 and ctrl.n_late == 0
    assert np.mean(ctrl.cmd_ms) < 1.5 and np.median(ctrl.win_cmd_ms) < 1.5
    d = ctrl.diagnostics()
    for k in ("jpf_ticks_to_end", "jpf_p0_rel_x", "jpf_p0_rel_y", "jpf_target_rel_x", "jpf_target_rel_y",
              "jpf_p_in", "jpf_sd", "jpf_n_snap", "jpf_n_flag", "jpf_in_window", "d_hat_ms", "n_junctions"):
        assert k in d and isinstance(d[k], float | int)


def test_oracle_timing_variant_runs_on_the_twin_truth():
    from chase.classical import junction_pf

    class Src:
        def __init__(self, tw):
            self.tw = tw

        def junction_info(self, t_ms):
            tw = self.tw
            P = float(tw.tp["ui_tick"][0])
            jx = int(tw.tp["junction_extra_ticks"][0])
            pid, ticks = int(tw.path_id[0]), int(tw.ticks[0])
            t_next = int(tw.t_ui[0]) / MS
            if ticks == 0:
                return {"pid": pid - 1, "ticks": -1, "t0_cur": t_next, "next_pid": pid, "t0_next": t_next,
                        "p0_next": tw.path_p0.get(pid, (0, 0)), "T": P, "jx": jx}
            last = int(tw.plen[0]) - 1
            p = np.clip(np.rint(tw.paths[0, last]), tw.box_lo[0], tw.box_hi[0])
            return {"pid": pid, "ticks": ticks, "t0_cur": tw.path_start.get(pid, float("nan")), "next_pid": pid + 1,
                    "t0_next": t_next + (last - int(tw.idx[0]) + 1 + jx) * P, "p0_next": (int(p[0]), int(p[1])),
                    "T": P, "jx": jx}

    orig = _TruthTwin._alloc

    def _alloc(self):
        orig(self)
        junction_pf.set_oracle(Src(self))

    _TruthTwin._alloc = _alloc
    try:
        tw, ctrl = _run("jpf_oracle_timing", "ideal", 200, 50.0, n_paths=4)
    finally:
        _TruthTwin._alloc = orig
        junction_pf.set_oracle(None)
    assert ctrl.n_windows >= 3
    for r in ctrl.junction_log:
        pid = min(tw.path_start, key=lambda p: abs(tw.path_start[p] - r["t0_post"]))
        assert abs(r["t0_post"] - tw.path_start[pid]) < 1.0
        assert np.hypot(*(r["p0_post"] - np.asarray(tw.path_p0[pid], float))) < 1.0
