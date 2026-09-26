"""TrustRegion (grow / shrink on a synthetic clamp, no misfire under lag) and ReachProbe (synthetic app + stub)."""
from __future__ import annotations

import time

import numpy as np
import pytest

from chase.online.limiter import ReachProbe, TrustRegion
from chase.online.verify import CommandTracker
from tests.online.synth import SynthApp


def drive_trust(app: SynthApp, tr: TrustRegion, seconds: float, tick_ms=8.0, pkt_ms=8.0, noise_px=20.0, seed=0):
    """Echo + noise controller clipped by `tr`; returns (n_cmds, n_out_of_clamp)."""
    rng = np.random.default_rng(seed)
    tracker = CommandTracker(150.0, 2000.0)
    n_cmd = 0
    t = 0.0
    next_tick, next_pkt = 0.0, 0.0
    while t < seconds * 1000.0:
        if t >= next_pkt:
            o = app.packet(t)
            tracker.on_packet(int(t * 1000), o.gx, o.gy, o.bx, o.by)
            next_pkt += pkt_ms
        if t >= next_tick:
            for oc in tracker.expire(int(t * 1000)):
                tr.observe(oc, t / 1000.0)
            gx, gy = app.snap
            x, y, _, _ = tr.clip(gx + 8 + rng.normal() * noise_px, gy + 8 + rng.normal() * noise_px)
            app.send(t, x, y)
            tracker.register(int(t * 1000), x, y)
            n_cmd += 1
            next_tick += tick_ms
        t += 1.0
    return n_cmd, app.n_oob


def test_trust_clip_stays_inside_box():
    tr = TrustRegion(lo=(28, 28), hi_init=(560, 640))
    for x, y in [(-100, 5000), (10000, -3), (300.4, 300.6), (559.6, 639.4)]:
        cx, cy, _, _ = tr.clip(x, y)
        assert 28 <= cx <= 560 and 28 <= cy <= 640
    tr.set_reach(0, 500, probed=True)
    assert tr.box()[1] == 500
    cx, _, edge, clipped = tr.clip(900, 100)
    assert cx == 500 and edge[0] and clipped


def test_trust_grows_to_clamp_and_shrinks_back():
    app = SynthApp(clamp_hi=(673, 688), lag_ms=10.0)
    tr = TrustRegion(lo=(28, 28), hi_init=(560, 600), hard_cap=(1900, 1200), freeze_s=60.0)
    n_cmd, n_oob = drive_trust(app, tr, 60.0)
    kinds = [(e["axis"], e["change"]) for e in tr.events]
    assert ("x", "grow") in kinds and ("x", "shrink") in kinds
    assert ("y", "grow") in kinds
    assert 673 - 24 <= tr.box()[1] <= 673, tr.box()
    assert 688 - 24 <= tr.box()[3] <= 688 + 16, tr.box()  # can overshoot by edge_px + grow_px before shrinking
    assert n_oob < 0.02 * n_cmd, (n_oob, n_cmd)  # out-of-range commands stay rare


@pytest.mark.parametrize("clamp", [(1900, 1200), (600, 620)])
def test_trust_no_misfire_under_lag(clamp):
    """Every command applied 300 ms late: nothing is verified within 150 ms, so no grow and no shrink."""
    app = SynthApp(clamp_hi=clamp, lag_ms=300.0)
    tr = TrustRegion(lo=(28, 28), hi_init=(560, 640))
    drive_trust(app, tr, 30.0)
    assert tr.events == [], tr.events[:5]
    assert tr.box() == (28, 560, 28, 640)


def test_trust_grow_capped_by_probed_reach():
    app = SynthApp(clamp_hi=(900, 900), lag_ms=10.0)
    tr = TrustRegion(lo=(28, 28), hi_init=(560, 600), start_at_reach=False)
    tr.set_reach(0, 593, probed=True)
    tr.set_reach(1, 640, probed=True)
    drive_trust(app, tr, 30.0)
    assert tr.box()[1] <= 593 and tr.box()[3] <= 640


# ------------------------------------------------------------------------------------------------ ReachProbe
def run_probe(app: SynthApp, probe: ReachProbe, pkt_ms=15.0, tick_ms=8.0, max_s=30.0):
    t, next_tick, next_pkt = 0.0, 0.0, 0.0
    probe.start(0.0)
    while not probe.done and t < max_s * 1000:
        if t >= next_pkt:
            o = app.packet(t)
            probe.on_packet(t, o.gx, o.gy, o.bx, o.by)
            next_pkt += pkt_ms
        if t >= next_tick:
            x, y, _ = probe.command(t)
            app.send(t, x, y)
            next_tick += tick_ms
        t += 1.0
    return probe.result


@pytest.mark.parametrize("clamp", [(595, 688), (673, 1000), (444, 520)])
def test_probe_finds_clamp_with_lag(clamp):
    app = SynthApp(clamp_hi=clamp, lag_ms=75.0, lag_jitter_ms=25.0, seed=1)
    res = run_probe(app, ReachProbe())
    assert res["status"] == ["ok", "ok"], res
    assert res["hi"] == [clamp[0] - 2, clamp[1] - 2]
    assert res["n_far"] <= 64
    assert app.n_oob <= 64


def test_probe_static_green_is_ambiguous():
    app = SynthApp(clamp_hi=(595, 688), lag_ms=20.0, green=lambda t: (900.0, 500.0))
    res = run_probe(app, ReachProbe())
    assert res["status"][0] == "ambiguous" and res["hi"][0] is None


def test_probe_unresponsive_app_fails_safely():
    app = SynthApp(clamp_hi=(595, 688), lag_ms=20.0, apply=False)
    app.blue = (0, 0)  # the app never applies anything (blue stuck at its reset position)
    res = run_probe(app, ReachProbe(max_post_ms=3000.0))
    assert res["hi"] == [None, None]
    assert all(s != "ok" for s in res["status"])
    assert res["n_far"] <= 32  # gave up after the first axis: no far commands on the second


def test_probe_against_stub_twin_with_clamp():
    """ReachProbe over TCP against the stub server with a configurable clamp (SingleTwin clamp_hi)."""
    from chase.online.io import OnlineTcpBackend
    from chase.sim.server import StubServerThread, make_twin

    twin = make_twin("nominal", seed=3, speed=200, size=50, clamp_hi=(673, 700))
    with StubServerThread(twin, port=0, tx_period_ms=6.5) as srv:
        be = OnlineTcpBackend("127.0.0.1", srv.port, reconnect=False)
        be.connect()
        probe = ReachProbe()
        t0 = time.perf_counter()
        probe.start(0.0)
        next_tick = 0.0
        while not probe.done and time.perf_counter() - t0 < 20.0:
            now_ms = (time.perf_counter() - t0) * 1000.0
            if now_ms >= next_tick:
                x, y, _ = probe.command(now_ms)
                be.send_position(x, y)
                next_tick += 8.0
            for _, o in be.recv_all(max(0.0, (next_tick - now_ms) / 1000.0)):
                probe.on_packet((time.perf_counter() - t0) * 1000.0, o.gx, o.gy, o.bx, o.by)
        be.close()
        res = probe.result
        oob = srv.stats.extra.get("oob_commands", 0)
    assert probe.done
    assert res["n_far"] <= 64 and oob <= res["n_far"]
    ok = [a for a in (0, 1) if res["status"][a] == "ok"]
    assert ok, res  # the green moves on the stub: at least one axis resolves
    for a in ok:
        assert res["hi"][a] == (673, 700)[a] - 2
