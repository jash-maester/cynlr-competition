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


def test_tight_regime_picks_the_slow_lead_and_latches():
    from types import SimpleNamespace

    from chase.online.actor import Actor

    sched = [{"min_pace_px_s": 150, "method": "twopoint", "tau_ms": 45.0, "continuous": True},
             {"tight": True, "method": "poly2", "tau_ms": 70.0, "continuous": True},
             {"method": "twopoint", "tau_ms": 45.0, "continuous": False}]
    ff = FlagFit()
    a = SimpleNamespace(_pert=None, lead_schedule=sched, lead_schedule_by="pace", _pace_ema=55.0, _tight=False,
                        _tight_count=0, ff_tight_n=1, ff_tight_max_pace=1e9, ff_tight_exit_pace=1e9, ff_tight_exit=1.25,
                        ff_tol_clip=(1.0, 60.0),
                        flagfit=ff, ff_tight_px=8.0, ff_calib_below_px=10.0, ff_calib_factor=0.67,
                        ff_apply={"apply_offset": False, "apply_tol": False, "feed_state": False}, fast=None,
                        explore=None)
    a._ff_tol = lambda: Actor._ff_tol(a)
    assert Actor._lead_entry(a)["method"] == "twopoint"          # no fit yet
    ff.W[:] = 6.0
    ff.accepted = [False, False]
    Actor._apply_flagfit(a)
    assert not a._tight                                          # all-hit lower bound cannot enter
    ff.accepted = [True, False]
    Actor._apply_flagfit(a)
    assert a._tight and Actor._lead_entry(a)["method"] == "poly2"
    ff.accepted = [False, False]
    ff.W[:] = 9.0
    Actor._apply_flagfit(a)
    assert a._tight                                              # latched below 1.25 x 8
    ff.W[:] = 12.0
    Actor._apply_flagfit(a)
    assert not a._tight
    a._pace_ema = 200.0
    assert Actor._lead_entry(a)["continuous"] is True and Actor._lead_entry(a)["method"] == "twopoint"
    ff.W[:] = 6.0
    assert abs(Actor._ff_tol(a) - 4.02) < 1e-6                   # calibrated below 10 px


def test_strict_tight_entry_needs_consecutive_slow_fits():
    from types import SimpleNamespace

    from chase.online.actor import Actor

    ff = FlagFit()
    fast = SimpleNamespace(lost=[False, False], c=np.zeros(2), max_px=45.0)
    a = SimpleNamespace(_pert=None, _pace_ema=70.0, _tight=False, _tight_count=0, ff_tight_n=3,
                        ff_tight_max_pace=62.0, ff_tight_exit_pace=72.0, ff_tight_exit=1.25, ff_tol_clip=(1.0, 60.0),
                        flagfit=ff, ff_tight_px=8.0,
                        ff_calib_below_px=10.0, ff_calib_factor=1.0,
                        ff_apply={"apply_offset": False, "apply_tol": False, "feed_state": False}, fast=fast,
                        explore=None)
    a._ff_tol = lambda: Actor._ff_tol(a)
    ff.W[:] = 5.0
    ff.accepted = [True, True]
    for _ in range(5):
        Actor._apply_flagfit(a)
    assert not a._tight                                          # speed-300 pace: never enters
    a._pace_ema = 52.0
    Actor._apply_flagfit(a)
    Actor._apply_flagfit(a)
    assert not a._tight                                          # two fits are not enough
    fast.lost = [True, False]
    Actor._apply_flagfit(a)
    assert not a._tight and a._tight_count == 0                  # lost resets the count
    fast.lost = [False, False]
    for _ in range(3):
        Actor._apply_flagfit(a)
    assert a._tight
    a._pace_ema = 80.0
    Actor._apply_flagfit(a)
    assert not a._tight                                          # leaves on a fast pace


def test_backlog_guard_turns_extrapolation_off(tmp_path):
    import json

    from chase.online.actor import Actor
    from chase.online.common import load_config
    from chase.sim.server import StubServerThread, make_twin

    cfg = load_config(None, {
        "probe": {"on_connect": False}, "trust": {"hi_init": [1200, 900], "grow_px": 0},
        "schedule": {"echo_at_start": False, "eval_every_min": 0, "echo_every_min": 0},
        "lead": {"enabled": True, "method": "poly2", "tau_ms": 70.0, "continuous": True,
                 "backlog_min_pk_s": 500.0, "backlog_resume_pk_s": 600.0},   # stub rate < 500: guard on
        "actor": {"metrics_every_s": 1.0}})
    twin = make_twin("nominal", seed=5, speed=200, size=50)
    with StubServerThread(twin, port=0, tx_period_ms=6.5) as srv:
        rc = Actor(cfg, tmp_path, host="127.0.0.1", port=srv.port, seconds=5.0).run()
    assert rc == 0
    ev = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["kind"] == "backlog" and e["on"] for e in ev)
