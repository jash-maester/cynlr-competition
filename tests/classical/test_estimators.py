"""Estimators of chase.classical.estimators / hedge on synthetic streams (known T, phase, N, delay)."""
from __future__ import annotations

import numpy as np
import pytest

from chase.classical.estimators import (
    LatencyEstimator,
    PhaseTracker,
    SegmentCounter,
    SnapshotTracker,
    StructuralFit,
    time_coverage,
)
from chase.classical.hedge import JunctionPosterior, choose_target, mc_first_points
from chase.sim import path

PANE = (1520, 1170)


def _sim_path(seed: int, n: int, p0=(600, 500)):
    rng = np.random.default_rng(seed)
    return path.generate_path_full(rng, p0, n, path.PathParams(*PANE))


# ------------------------------------------------------------------------------------------ snapshots
def test_snapshot_tracker_counts_distinct_snapshots_and_refresh_interval():
    st = SnapshotTracker(36.0)
    pkt_ms, refresh_ms = 6.5, 39.0
    out = []
    for k in range(200):
        t = k * pkt_ms
        v = int(t // refresh_ms)  # a new value every refresh; the app's first snapshot is (0, 0)
        s = st.observe(t, 100 + 7 * v if v else 0, 200 + 3 * v if v else 0)
        if s is not None:
            out.append(s)
    assert st.n_snapshots == len(out) >= 30
    ivals = np.diff([t for t, _v in out])
    assert np.all(ivals >= 28.0)
    assert abs(st.refresh_ms - refresh_ms) < 1.0


# ------------------------------------------------------------------------------------------ structural fit
@pytest.mark.parametrize("n", [100, 300])
def test_structural_fit_recovers_seeds_and_shift(n):
    gp = _sim_path(11, n)
    pth = gp.path
    sf = StructuralFit(n, *PANE)
    ns = np.arange(3, 3 + 7 * 30, 7)  # 30 snapshots, 7 ticks apart
    gs = np.rint(pth[ns])
    # incremental use, as in the controller: the first fit searches the shift, later ones are warm-started
    # (a cold fit of many samples can settle in a wrong length-ratio optimum)
    shifts = range(-6, 7)
    g_first = 3  # our belief: indices ns - 3; the truth is 3 ticks later
    for L in range(4, 31):
        sf.fit(ns[:L] - g_first, gs[:L], np.array(gp.seeds[0], float), shifts=shifts, shift_prior=g_first)
        g_first -= sf.shift
        shifts = (-1, 0, 1) if L < 12 else (0,)
    # at 2 px/tick (n = 300) the positions alone pin the first tick only to ±2 ticks; the controller adds the
    # previous path's end as a prior
    assert abs(g_first) <= (0 if n == 100 else 2)
    assert sf.ok and sf.rms < 0.6
    idx = np.arange(1, 3 * n - 1)
    err = np.abs(sf.predict_index(idx - g_first) - pth[idx]).max(axis=1)
    assert err[: ns[-1] + 10].max() < 4.0  # exact over the observed range and 10 ticks beyond
    assert np.abs(sf.seeds[:2] - gp.seeds[:2]).max() < 6.0  # seeds 0/1 pinned by the data


def test_structural_fit_rejects_a_wrong_model():
    n = 100
    gp = _sim_path(5, n)
    sf = StructuralFit(n, *PANE, max_rms=2.0)
    ns = np.arange(3, 3 + 7 * 20, 7)
    wobble = 15.0 * np.sin(np.arange(20) * np.pi / 2)  # a 4-snapshot wobble: no 10-control-point spline does that
    gs = np.rint(gp.path[ns]) + np.stack([wobble, -wobble], axis=1)
    sf.fit(ns, gs, np.array(gp.seeds[0], float), shifts=(0,))
    assert not sf.ok


# ------------------------------------------------------------------------------------------ phase tracker
def test_phase_tracker_recovers_period_and_phase():
    T, t0 = 6.0, 123.4
    pt = PhaseTracker(5.5, prior_pairs=0)
    xs = t0 + 0.3 + np.arange(0, 400, 7.09) * T  # samples 7.09 ticks apart, 0.3 T after the tick
    g0 = int(np.floor((xs[0] - t0) / T))
    pt.start(xs[0])
    for x in xs[1:]:
        g = int(np.floor((x - t0) / T)) - g0
        pt.add(x, g)
    assert abs(pt.T - T) < 0.03
    # t0 is the origin extrapolated over ~400 ticks (a 0.3 % period error moves it by a tick); what matters is
    # the local prediction: the tick drawn a few ticks after the last sample
    for dx in (0.1, 2.0, 5 * T + 0.1, 12 * T + 3.0):
        x = xs[-1] + dx
        assert pt.predict_int(x) == int(np.floor((x - t0) / T)) - g0


def test_phase_tracker_reanchors_on_a_stall():
    T = 5.5
    pt = PhaseTracker(T)
    pt.start(100.0)
    for k in range(1, 12):
        pt.add(100.0 + k * 39.0, int((k * 39.0) // T))
    stall = 22.0  # the UI paused 4 ticks: later samples are drawn 22 ms later than the old phase says
    x_new = 100.0 + 12 * 39.0 + stall
    assert pt.predict_int(x_new) != int((12 * 39.0) // T)  # the old phase mis-predicts the stalled tick
    for k in range(12, 16):
        x = 100.0 + k * 39.0 + stall
        pt.add(x, int((k * 39.0) // T))
    assert pt.n_slips >= 1
    x_new = 100.0 + 16 * 39.0 + stall
    assert pt.predict_int(x_new) == int((16 * 39.0) // T)  # re-anchored on the new phase


# ------------------------------------------------------------------------------------------ N̂ / period
def test_segment_counter_recovers_n_from_the_junction_period():
    T, N = 5.5, 300
    sc = SegmentCounter(prior=200, tick_ms=T, jx=1.0)
    t = 1000.0
    for _ in range(4):
        sc.path_started(t)
        t += (3 * N - 2 + 1) * T
    assert sc.measured and sc.n_hat == N
    assert abs(sc.tick_ms_given_n(N) - T) < 1e-9


# ------------------------------------------------------------------------------------------ latency
def test_latency_estimator_brackets_the_delay_with_a_command_clock():
    d_true = 1.7
    le = LatencyEstimator(obs_mode="abs_diff", dither=False)
    pkt, clk = 6.5, 5.5
    g = np.array([500, 400])
    cmds = []  # (t_send, x, y)
    t_pkt, t_cmd = 0.0, 0.3
    k = 0
    active = None
    while t_pkt < 800.0:
        while t_cmd <= t_pkt:
            x, y = 600 + k, 450 + (k % 3)
            le.record_command(t_cmd, x, y)
            cmds.append((t_cmd, x, y))
            k += 1
            t_cmd += clk
        for c in cmds:  # the app applied every command d_true after its send time
            if c[0] + d_true <= t_pkt:
                active = c
        if active is not None:
            le.observe(t_pkt, int(g[0]), int(g[1]), abs(int(g[0]) - active[1]), abs(int(g[1]) - active[2]))
        t_pkt += pkt
    assert le.n_samples > 30
    assert le.d_lo - 0.05 <= d_true <= le.d_hi + 0.05
    assert abs(le.d_hat - d_true) < 1.0


def test_time_coverage_spans_the_active_window():
    times, w, sig = time_coverage(100.0, 1.0, 3.0, 6.0, n_points=3)
    assert np.allclose(w, 1 / 3) and times.min() >= 102.0 and times.max() <= 108.0 and sig > 0


# ------------------------------------------------------------------------------------------ hedge
def test_mc_first_points_match_the_generator_and_the_posterior_locks_onto_the_true_path():
    rng = np.random.default_rng(3)
    n, p0 = 100, np.array([700, 600])
    rel = mc_first_points(rng, p0, n, *PANE, S=64, K=40)
    assert rel.shape == (64, 40, 2)
    # a path generated by the simulator from the same start is one of the family: its first drawn points are
    # within the spread of the MC first points, and conditioning on 3 of its snapshots makes the right
    # first-tick hypothesis the mode
    gp = _sim_path(21, n, tuple(p0))
    drawn = np.rint(gp.path[1:41])  # path index 1 is drawn at the first tick
    assert np.abs(drawn[0] - p0).max() < np.abs(rel[:, 0]).max() + 1
    hyps = np.arange(95, 106)
    post = JunctionPosterior(hyps, np.ones(len(hyps)), p0, np.concatenate([rel, (drawn - p0)[None]]), 1.0)
    for k in (8, 15, 22):
        post.condition(100 + k, drawn[k])
    assert post.h_mode == 100


def test_choose_target_prefers_the_densest_box():
    pts = np.concatenate([np.full((60, 2), [100.0, 100.0]), np.full((40, 2), [140.0, 100.0])])
    w = np.ones(100) / 100
    c, score = choose_target([(1.0, pts, w)], [], half=10.5)
    assert abs(c[0] - 100) <= 10 and abs(c[1] - 100) <= 1 and score > 0.55  # any box over the 60-cluster
    c, _ = choose_target([(1.0, pts, w)], [], half=25.5)  # a box wide enough for both clusters
    assert 100 <= c[0] <= 140
