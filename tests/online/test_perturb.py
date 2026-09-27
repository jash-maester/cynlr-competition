"""Perturbation schedule (chase/online/perturb.py) and its actor hook against the stub."""
import json
import math

import pytest

from chase.online.perturb import Perturber, expand


def test_expand_kicks_and_curriculum():
    bl = expand([{"kind": "kicks", "from_s": 10, "to_s": 40, "every_s": 8, "px": [60, 90], "dur_s": 0.25},
                 {"kind": "random_curriculum", "from_s": 0, "to_s": 300}], seed=1)
    kicks = [b for b in bl if b.kind == "kick" and b.start >= 10 and b.start < 40 and b.params]
    assert len([b for b in bl if b.kind == "kick" and 10 <= b.start < 40]) >= 4
    for b in kicks:
        assert 40 <= math.hypot(b.params["dx"], b.params["dy"]) <= 90.5
    kinds = {b.kind for b in bl}
    assert {"kick", "bias", "jitter"} <= kinds
    assert [b.id for b in bl] == list(range(len(bl)))


def test_step_combines_and_logs_once():
    p = Perturber([{"kind": "bias", "at_s": 10, "dur_s": 20, "dx": 30, "dy": 0},
                   {"kind": "kick", "at_s": 15, "dur_s": 1, "dx": 5, "dy": -5},
                   {"kind": "delay", "at_s": 12, "dur_s": 5, "ms": 80},
                   {"kind": "mode", "at_s": 25, "dur_s": 3, "mode": "echo"},
                   {"kind": "config", "at_s": 11, "speed": 300, "size": 50}])
    a, ev, cfg = p.step(5.0)
    assert a.kinds == () and not ev and not cfg
    a, ev, cfg = p.step(11.0)
    assert (a.dx, a.dy) == (30, 0) and cfg == [(300, 50.0, False)] and len(ev) == 2
    a, ev, cfg = p.step(11.5)
    assert not cfg and not ev
    a, ev, _ = p.step(15.5)
    assert (a.dx, a.dy) == (35, -5) and a.delay_ms == 80 and set(a.kinds) == {"bias", "kick", "delay"}
    a, ev, _ = p.step(26.0)
    assert a.mode == "echo" and a.delay_ms == 0 and {e["type"] for e in ev if e["kind"] == "perturb_end"} == {"kick", "delay"}
    a, ev, _ = p.step(40.0)
    assert a.kinds == () and {e["type"] for e in ev} == {"bias", "mode"}


def test_unknown_kind():
    with pytest.raises(ValueError):
        expand([{"kind": "nope", "at_s": 0}])


def test_actor_applies_perturbations_against_stub(tmp_path):
    from chase.online.actor import Actor
    from chase.online.common import load_config
    from chase.sim.server import StubServerThread, make_twin

    cfg = load_config(None, {
        "probe": {"on_connect": False}, "trust": {"hi_init": [1200, 900], "grow_px": 0},
        "schedule": {"echo_at_start": False, "eval_every_min": 0, "echo_every_min": 0},
        "perturb": {"seed": 3, "schedule": [
            {"kind": "bias", "at_s": 2, "dur_s": 3, "dx": 60, "dy": 0},
            {"kind": "config", "at_s": 6, "speed": 300, "size": 70},
            {"kind": "mode", "at_s": 7, "dur_s": 2, "mode": "echo"}]},
        "actor": {"metrics_every_s": 1.0}})
    twin = make_twin("nominal", seed=3, speed=200, size=50)
    with StubServerThread(twin, port=0, tx_period_ms=6.5) as srv:
        rc = Actor(cfg, tmp_path, host="127.0.0.1", port=srv.port, seconds=10.0).run()
    assert rc == 0
    ev = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    starts = [e for e in ev if e["kind"] == "perturb_start"]
    assert {e["type"] for e in starts} == {"bias", "config", "mode"}
    assert any(e["kind"] == "perturb_end" and e["type"] == "bias" for e in ev)
    assert any(e["kind"] == "mode" and e["mode"] == "echo" for e in ev)
    import csv
    with open(tmp_path / "metrics.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert any(r["perturb"] == "bias" for r in rows)
    # during the bias the misses rise (60 px > 2T = 37.6 px on x)
    bias_rows = [r for r in rows if r["perturb"] == "bias" and int(r["packets"]) > 20]
    clean_rows = [r for r in rows if r["perturb"] == "none" and r["mode"] == "train" and int(r["packets"]) > 20]
    if bias_rows and clean_rows:
        assert min(float(r["hit_pct"]) for r in bias_rows) < max(float(r["hit_pct"]) for r in clean_rows)
