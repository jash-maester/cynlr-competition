"""Filter controllers on the stub app (known cubic path + delay), the registry and a tiny eval grid."""
from __future__ import annotations

import numpy as np
import pytest

from chase.classical import registry
from chase.classical.base import Controller, ControllerConfig
from chase.classical.eval_grid import markdown_table, run_cell, run_grid
from chase.classical.filters import FilterController, PaneEstimate
from tests.classical.test_delay import StubApp, cubic, line

FILTERS = ["lead", "poly", "abg", "kalman_ca", "kalman_cj", "imm"]


@pytest.mark.parametrize("name", FILTERS)
@pytest.mark.parametrize("delay,clock", [(0.1, None), (4.0, 5.5)])
def test_each_filter_tracks_a_cubic_path_through_the_delay(name, delay, clock):
    """Speed-300-like motion, box ±24.4 px, forecast horizon ≈ 65 ms: every filter must be far better than
    echo (which lags by ~40 px) and its green estimate unbiased along the track to within a few px."""
    cfg = ControllerConfig(speed=300, size=25.0, pane_w_guess=5000, pane_h_guess=5000)  # unbounded path
    ctrl = registry.make(name)
    assert isinstance(ctrl, Controller) and ctrl.name == name
    ctrl.reset(cfg)
    app = StubApp(cubic, T_ms=3000.0, delay=delay)
    r = app.run(ctrl, clock=clock, two_t=24.4)
    echo = registry.make("echo")
    echo.reset(cfg)
    r_echo = StubApp(cubic, T_ms=3000.0, delay=delay).run(echo, clock=clock, two_t=24.4)
    assert r_echo["err_pct"] > 40.0
    assert r["err_pct"] < 12.0, r
    assert abs(r["along_mean"]) < 5.0 and r["along_std"] < 12.0, r
    d = ctrl.diagnostics()
    assert d["n_junctions"] <= 2  # a smooth path: no junctions
    assert d["n_snapshots"] > 50 and d["n_delay_samples"] > 20
    assert abs(d["d_hat_ms"] - delay) < (3.5 if clock is None else 1.0)
    assert 45.0 < d["horizon_ms"] < 90.0
    for k in ("v_hat_x", "v_hat_y", "sigma_x", "sigma_y", "base_x", "base_y", "d_sigma_ms"):
        assert isinstance(d[k], (int, float))


def test_junction_is_detected_once_and_the_filter_recovers():
    """A velocity flip (position continuous) must fire the gate about once and be tracked again quickly."""

    def path(t):
        if t < 1500.0:
            return np.array([300.0 + 0.8 * t, 500.0 + 0.3 * t])
        return np.array([300.0 + 0.8 * 1500 - 0.8 * (t - 1500), 500.0 + 0.3 * 1500 - 0.3 * (t - 1500)])

    ctrl = registry.make("kalman_ca")
    ctrl.reset(ControllerConfig(speed=300, size=25.0, pane_w_guess=5000, pane_h_guess=5000))
    app = StubApp(path, T_ms=3000.0, delay=0.1)
    r = app.run(ctrl, two_t=24.4, t_start=600.0)
    d = ctrl.diagnostics()
    assert 1 <= d["n_junctions"] <= 2
    assert r["err_pct"] < 15.0  # ~the junction transient (a few hundred ms) out of 2.4 s


def test_commands_are_top_left_with_the_size_offset_and_clipped_to_the_pane():
    ctrl = registry.make("lead")
    ctrl.reset(ControllerConfig(speed=500, size=100.0, pane_w_guess=1000, pane_h_guess=800))
    assert ctrl.offset == 56 - 20 and ctrl.two_t == pytest.approx(8.0)
    # before any timed sample: echo of the latest valid green + offset, clipped to [28, W-28]
    ctrl.observe(0, 0, 0, 0, 0, False, False)
    assert ctrl.command(300) == (36, 36)  # no valid green yet: (0, 0) + offset, inside the clamp box
    ctrl.observe(6500, 990, 100, 0, 0, False, False)  # beyond the guessed pane: the estimate grows
    assert ctrl.command(6800) == (990, 136)
    assert ctrl.pane.hi[0] == 990 and ctrl.pane.hi[1] == 800 - 28
    pe = PaneEstimate(1520, 1170)
    assert pe.clip(np.array([5, 2000])).tolist() == [28, 1142]


def test_dither_is_visible_in_diagnostics_and_off_for_a_narrow_box():
    c = registry.make("kalman_ca", dither=False)
    assert isinstance(c, FilterController) and c.delay.dither is False
    c2 = registry.make("kalman_ca")
    c2.reset(ControllerConfig(speed=500, size=10.0))
    assert c2.two_t == pytest.approx(0.8) and c2.delay.box_half == pytest.approx(0.8)
    c2.observe(0, 100, 100, 0, 0, False, False)
    assert c2.command(300) == c2.command(6800) == (86, 86)  # identical commands, no dither at 2T = 0.8


def test_registry_instantiates_everything_and_merges_tuned_knobs(tmp_path):
    names = registry.available()
    assert set(FILTERS + ["echo"]) <= set(names)
    for n in names:
        c = registry.make(n)
        assert isinstance(c, Controller)
    with pytest.raises(KeyError):
        registry.make("nope")
    y = tmp_path / "tuned.yaml"
    y.write_text("kalman_ca:\n  nominal:\n    q_px: 1.5\n    gate_px: 9.0\n")
    c = registry.make("kalman_ca", profile="nominal", tuned=y)
    assert c.gate_px == 9.0 and c.predictor.q == pytest.approx(
        registry.make("kalman_ca", q_px=1.5).predictor.q)
    c = registry.make("kalman_ca", profile="nominal", tuned=y, gate_px=4.0)  # explicit kw wins
    assert c.gate_px == 4.0
    # a profile without its own entry falls back to the nominal knobs (a client cannot know its profile)
    assert registry.make("kalman_ca", profile="harsh", tuned=y).gate_px == 9.0
    y.write_text("kalman_ca:\n  harsh:\n    gate_px: 7.0\n")
    assert registry.make("kalman_ca", profile="s_relaxed", tuned=y).gate_px == 6.0  # no entry, no nominal: defaults
    assert registry.load_tuned(tmp_path / "missing.yaml") == {}


def test_eval_grid_runs_a_tiny_grid_with_common_random_numbers():
    res = run_grid(["echo", "kalman_ca"], ["ideal"], [(200, 50)], n_paths=2, seed=100_000,
                   command_clock_ms=[None, 5.5], workers=1)
    assert len(res) == 4
    for r in res:
        assert r.n_paths == 2 and len(r.errors) == 2 and 0.0 <= r.mean <= 100.0
        assert r.n_ticks > 0 and abs(sum(r.budget.values()) - (1.0 if r.n_flagged else 0.0)) < 1e-9
        assert r.ci_lo <= r.pass_rate <= r.ci_hi
    kf = [r for r in res if r.name == "kalman_ca"]
    ec = [r for r in res if r.name == "echo"]
    assert all(k.mean < e.mean for k, e in zip(kf, ec))
    assert np.isfinite(kf[0].horizon_ms) and np.isfinite(kf[0].d_hat_ms) and np.isfinite(kf[0].d_true_ms)
    table = markdown_table(res)
    assert "**kalman_ca**" in table and "5.5 ms" in table and "packet" in table
    # common random numbers: the same controller twice gives identical paths
    a = run_cell("echo", "ideal", 200, 50, n_paths=2, seed=100_000)
    assert a.errors == ec[0].errors and a.extra["n_packets"] == ec[0].extra["n_packets"]


def test_a_diverged_forecast_falls_back_to_the_latest_green():
    ctrl = registry.make("lead")
    ctrl.reset(ControllerConfig(speed=200, size=50.0))
    ctrl.observe(0, 300, 300, 0, 0, False, False)
    ctrl.predictor.n_samples = 3
    ctrl.predictor.forecast = lambda dt: (np.array([np.inf, 1e12]), np.array([np.nan, np.nan]))
    x, y = ctrl.command(500)
    assert (x, y) == (300 + 8, 300 + 8) and ctrl.diagnostics()["n_diverged"] == 1
    from chase.classical.delay import choose_target
    t = choose_target(np.array([[np.inf, np.nan]]), np.array([[1.0, 1.0]]), np.ones(1), 2.0)
    assert t.dtype == np.int64 and np.all(np.abs(t) <= 1e7)


def test_line_helper_is_a_straight_line():
    f = line((1.0, 2.0), (0.0, 0.0))
    assert np.allclose(f(10.0), [10.0, 20.0])
