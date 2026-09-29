"""Online flag fit (chase/online/flagfit.py): recovers offset, tolerance and lag from synthetic flags; actor wiring."""
import numpy as np

from chase.online.flagfit import FlagFit, best_interval


def test_best_interval_simple():
    r = np.array([-10.0, -3, -1, 0, 2, 3, 9])
    hit = np.array([False, True, True, True, True, True, False])
    c, half, score = best_interval(r, hit)
    assert score == 5 and abs(c) < 1e-9 and half == 3.0


def test_recovers_offset_tolerance_and_lag():
    rng = np.random.default_rng(0)
    ff = FlagFit(window=900, every_s=1.0, ema=1.0)
    c_true, W, tau = (7.0, -4.0), 5.0, 60.0
    for k in range(1800):
        t = k / 60.0
        v = rng.normal(0, 0.2, 2)                        # px/ms
        g = rng.uniform(100, 900, 2)
        cmd = g + v * tau + 3.0 + np.asarray(c_true) + rng.normal(0, 5.0, 2)  # off = 3 known
        e = np.abs(cmd - g - v * tau - 3.0 - np.asarray(c_true)) >= W
        ff.on_packet(t, tuple(cmd), tuple(g), tuple(v), 3.0, bool(e[0]), bool(e[1]))
    assert all(ff.accepted)
    assert np.allclose(ff.c, c_true, atol=1.0)
    assert abs(ff.tolerance_px() - W) < 1.0
    assert abs(ff.tau_ms - tau) <= 10.0


def test_not_accepted_without_misses_and_reset():
    ff = FlagFit(window=200, every_s=0.1)
    for k in range(300):
        ff.on_packet(k / 60.0, (10.0, 10.0), (10.0, 10.0), (0.0, 0.0), 0.0, False, False)
    assert ff.accepted == [False, False] and ff.tolerance_px() >= 0  # all hits: only the lower bound moves
    ff.reset()
    assert len(ff._buf) == 0


def test_actor_runs_with_flagfit_and_lead_schedule(tmp_path):
    import csv

    from chase.online.actor import Actor
    from chase.online.common import load_config
    from chase.sim.server import StubServerThread, make_twin

    cfg = load_config(None, {
        "probe": {"on_connect": False}, "trust": {"hi_init": [1200, 900], "grow_px": 0},
        "schedule": {"echo_at_start": False, "eval_every_min": 0, "echo_every_min": 0},
        "lead": {"enabled": True, "schedule_by": "pace", "schedule": [
            {"min_pace_px_s": 150, "method": "twopoint", "tau_ms": 45.0, "continuous": True, "resend_every": 3},
            {"min_pace_px_s": 0, "method": "poly2", "tau_ms": 70.0, "continuous": True, "resend_every": 3}]},
        "adapt": {"enabled": True, "wide_search": True, "lock_on": True},
        "explore": {"enabled": True, "known_tol": False},
        "flagfit": {"enabled": True, "every_s": 0.5, "apply_offset": True, "apply_tau": True, "apply_tol": True,
                    "feed_state": True},
        "actor": {"metrics_every_s": 1.0}})
    twin = make_twin("nominal", seed=4, speed=200, size=50)
    with StubServerThread(twin, port=0, tx_period_ms=6.5) as srv:
        rc = Actor(cfg, tmp_path, host="127.0.0.1", port=srv.port, seconds=10.0).run()
    assert rc == 0
    with open(tmp_path / "metrics.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and "ff_tau_ms" in rows[0] and "pace_px_s" in rows[0] and "state_speed" in rows[0]
    assert any(np.isfinite(float(r["pace_px_s"])) for r in rows)


def test_all_hits_raise_the_tolerance_lower_bound():
    rng = np.random.default_rng(1)
    ff = FlagFit(window=600, every_s=1.0)
    ff.W[:] = 2.0                                        # stale value from a tight setting
    for k in range(900):
        d = rng.uniform(-20, 20, 2)                      # |error| up to 20 px, all hits (wide tolerance)
        ff.on_packet(k / 60.0, (100 + d[0], 100 + d[1]), (100.0, 100.0), (0.0, 0.0), 0.0, False, False)
    assert ff.accepted == [False, False]
    assert (ff.W > 18).all() and ff.n_fits > 0
