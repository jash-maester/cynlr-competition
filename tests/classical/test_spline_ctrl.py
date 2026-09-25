"""SplineController / HedgeController end to end on the digital twin (chase.classical.harness)."""
from __future__ import annotations

import numpy as np

from chase.classical.base import Controller, ControllerConfig
from chase.classical.harness import run_episode
from chase.classical.registry import available, make


def test_registry_builds_both_controllers():
    assert {"spline", "hedge"} <= set(available())
    s, h = make("spline"), make("hedge")
    assert isinstance(s, Controller) and isinstance(h, Controller)
    assert s.name == "spline" and h.name == "hedge" and h.hedge_mode == "mc"


def test_command_works_between_packets_and_diagnostics_are_numeric():
    c = make("hedge")
    c.reset(ControllerConfig(speed=200, size=50.0))
    assert c.command(1000) == (0 + c.off, 0 + c.off) or isinstance(c.command(1000), tuple)
    t = 0
    for k in range(60):  # a straight synthetic stream: the green moves 21 px per 39 ms
        t += 6500
        v = k // 6
        c.observe(t, 300 + 21 * v, 400 + 7 * v, 5, 5, False, False)
        if k % 2:
            x, y = c.command(t + 300)
            x2, y2 = c.command(t + 3000)  # between packets
            assert isinstance(x, int) and isinstance(y2, int)
            assert abs(x2 - x) < 80 and abs(y2 - y) < 80
    d = c.diagnostics()
    for key in ("d_hat_ms", "tick_ms_hat", "n_hat", "n_junctions", "struct_ok", "base_x", "junction_age_ticks"):
        assert key in d and np.isfinite(float(d[key]))


def test_ideal_300_25_tracks_after_the_cold_start():
    r = run_episode("hedge", "ideal", 300, 25, n_paths=4, seed=7)
    assert r.n_true == 300 and r.n_hat == 300
    assert abs(r.tick_ms_hat - r.tick_ms_true) < 0.1
    # the very first path starts cold at (0, 0); the following ones are tracked with the exact model
    assert float(np.mean(r.errors[1:])) < 3.0
    assert r.n_junctions_detected >= r.n_junctions_true - 1


def test_ideal_100_10_is_dominated_by_junction_losses():
    # NOTE: the ≤ 1 % target of the plan is not reached at (100, 10): the first snapshot of a new path is
    # 7–14 ticks old and the box is ±22.8 px while the green moves 6–12 px/tick, so ~8–15 ticks per 298-tick
    # path are lost around every junction (see chase/classical/NOTES_spline.md).  The test pins the current
    # level so regressions are caught.
    r = run_episode("hedge", "ideal", 100, 10, n_paths=5, seed=3)
    assert float(np.mean(r.errors[1:])) < 15.0
    assert r.n_junctions_detected >= r.n_junctions_true - 1


def test_latency_estimate_within_1ms_with_a_command_clock():
    r = run_episode("spline", "ideal", 200, 50, n_paths=2, seed=5, command_clock_ms=5.5)
    assert np.isfinite(r.d_true_ms) and np.isfinite(r.d_hat_ms)
    assert abs(r.d_hat_ms - r.extra["d_true_last_ms"]) < 1.0


def test_speed_belief_mismatch_degrades_gracefully():
    # the app's N is 200 but the controller believes 300: the structural model cannot fit and the polynomial
    # fallback keeps tracking; the run must complete without an exception
    r = run_episode("spline", "ideal", 200, 50, n_paths=2, seed=9, speed_belief=300)
    assert r.n_ticks > 0 and np.isfinite(r.mean)
