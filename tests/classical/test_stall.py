"""UI-stall detector and the stall-aware controllers (chase/classical/stall.py): the detector on synthetic packet
streams with known stalls, jpf_sa == jpf when no stall is detected, registry / tuned knobs, and the optional SAC
feature block (dims, names, zeros on a base without stall diagnostics)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from chase.classical import registry
from chase.classical.base import ControllerConfig
from chase.classical.junction_pf import JunctionClock
from chase.classical.stall import (
    STALL_DIAG_KEYS,
    StallAwareJPF,
    StallAwareJunctionClock,
    StallAwareLeadController,
    StallDetector,
    along_deficit_ms,
)
from chase.rl.features import JPF_FEATURE_NAMES, STALL_FEATURE_NAMES, ExtraFeatures, FeatureConfig

REPO = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------ synthetic app
def synth_packets(stalls, dur_ms=4000.0, v=(0.8, 0.3), T=5.5, tx=6.5, refresh=36.0, x0=(100.0, 100.0),
                  turn_every=None):
    """A minimal app: the green steps along a straight line (or a zig-zag with ``turn_every`` ticks per leg) every
    T ms; a stall (start, L) delays the tick after ``start`` by L (the green and the scoring freeze); the TX loop
    sends every ``tx`` ms the *previous* snapshot (refreshed when ≥ ``refresh`` ms old).  Returns (packets, ticks)
    with packets = [(t_ms, gx, gy)]."""
    stalls = sorted(stalls)
    ticks, t, i, s = [], 0.0, 0, 0
    while t < dur_ms + 200:
        t_next = t + T
        while s < len(stalls) and stalls[s][0] <= t_next:
            t_next += stalls[s][1]
            s += 1
        t = t_next
        ticks.append((t, i))
        i += 1
    ts = np.array([a for a, _ in ticks])
    vv = np.asarray(v, float) * T

    def pos(k):
        if turn_every is None:
            p = np.asarray(x0) + vv * k
        else:
            leg, r = divmod(k, turn_every)
            d = np.array([vv[0], vv[1] if leg % 2 == 0 else -vv[1]])
            p = np.asarray(x0) + np.array([vv[0] * turn_every * leg, 0.0]) + d * r
            p[1] = x0[1] + (vv[1] * r if leg % 2 == 0 else vv[1] * (turn_every - r))
        return np.rint(p).astype(int)

    def green(tq):
        j = int(np.searchsorted(ts, tq, side="right")) - 1
        return pos(ticks[j][1]) if j >= 0 else pos(0)

    out, snap_cur, snap_prev, t_snap = [], pos(0), pos(0), -1e9
    t_tx = 3.0
    while t_tx < dur_ms:
        if t_tx - t_snap >= refresh:
            snap_prev, snap_cur, t_snap = snap_cur, green(t_tx), t_tx
        out.append((t_tx + 0.1, int(snap_prev[0]), int(snap_prev[1])))
        t_tx += tx
    return out, ticks


def run_detector(packets, **kw):
    det = StallDetector(36.0, 5.5, **kw)
    active_at = []
    for t, x, y in packets:
        det.observe(t, x, y)
        if det.active:
            active_at.append(t)
    return det, active_at


# ------------------------------------------------------------------------------------------ detector
STALLS = [(900.0, 30.0), (1700.0, 50.0), (2500.0, 20.0), (3200.0, 120.0)]


def test_detector_finds_known_stalls_on_a_straight_run():
    pk, _ = synth_packets(STALLS, dur_ms=4200.0)
    det, active_at = run_detector(pk)
    ev = det.events
    for s, L in STALLS:
        near = [e for e in ev if -45.0 <= e.onset_ms - s <= 45.0 + L]
        assert near, f"stall at {s} ms not detected"
        # a stall straddling a snapshot capture can be under-measured by the part before the capture (the
        # one-step fit; NOTES_stall.md): at most ~30 % here, never over-measured by more than ~2 ticks
        tot = sum(e.length_ms for e in near)
        assert 0.65 * L <= tot <= L + 12.0, (s, L, [(e.onset_ms, e.length_ms) for e in near])
    # no event away from the stalls (precision on a clean stream)
    far = [e for e in ev if not any(-45.0 <= e.onset_ms - s <= 45.0 + L for s, L in STALLS)]
    assert not far, [(e.onset_ms, e.length_ms) for e in far]
    # the long stall is visible while in progress, the short ones are not
    assert any(3200.0 < t < 3200.0 + 120.0 + 120.0 for t in active_at)
    assert not any(800.0 < t < 1100.0 for t in active_at)
    # totals: all stalls, and a window that holds only the second one
    assert det.total_between(-np.inf, np.inf) == pytest.approx(sum(L for _, L in STALLS), abs=25.0)
    assert 0.65 * 50.0 <= det.total_between(1500.0, 2000.0) <= 62.0
    d = det.diagnostics(path_start_ms=1500.0, tick_ms=5.5)
    assert set(STALL_DIAG_KEYS) <= set(d)
    assert d["ticks_lost_estimate"] == pytest.approx(d["stalls_in_current_path_ms"] / 5.5)


def test_detector_quiet_without_stalls_and_through_turns():
    pk, _ = synth_packets([], dur_ms=4000.0)
    det, active_at = run_detector(pk)
    assert not det.events and not active_at and det.total_between(-np.inf, np.inf) == 0.0
    # a zig-zag (sharp direction change every 60 ticks = a junction-like kink) with one stall mid-leg
    pk, _ = synth_packets([(1500.0, 40.0)], dur_ms=4000.0, turn_every=60)
    det, _ = run_detector(pk)
    near = [e for e in det.events if -45.0 <= e.onset_ms - 1500.0 <= 85.0]
    assert near and abs(sum(e.length_ms for e in near) - 40.0) <= 12.0
    assert len(det.events) - len(near) <= 1  # at most one spurious event at the ~7 kinks


def test_along_deficit():
    v = np.array([1.0, 0.0])
    assert along_deficit_ms([19.0, 0.0], 39.0, v) == pytest.approx(20.0)
    assert np.isnan(along_deficit_ms([19.0, 15.0], 39.0, v))    # turned: not a stall
    assert np.isnan(along_deficit_ms([1.0, 0.0], 39.0, [0.05, 0.0]))  # too slow to tell


# ------------------------------------------------------------------------------------------ clock
def test_stall_free_clock_removes_measured_stalls_from_the_period():
    class _Det:  # a detector stub with fixed events: 40 ms of stall inside the second path
        def __init__(self):
            self.ev = [(3000.0, 40.0)]

        def total_before(self, t):
            return sum(L for s, L in self.ev if s <= t)

        def active_excess_ms(self, t=None):
            return 0.0

    N, T = 200, 5.5
    P = (3 * N - 1) * T
    starts = [1000.0, 1000.0 + P, 1000.0 + 2 * P + 40.0]  # the stall delays the third junction by 40 ms
    plain, sa = JunctionClock(N, T), StallAwareJunctionClock(N, T, det=_Det())
    for t0 in starts:
        plain.add_start(t0)
        sa.add_start(t0)
    assert sa.P == pytest.approx(P, abs=1.0)            # stall-free period
    assert plain.P > P + 15.0                           # the plain clock absorbs the stall into its period
    t_pred, _ = sa.predict(starts[-1] + 100.0)
    assert t_pred == pytest.approx(starts[-1] + P, abs=2.0)
    sa.det.ev.append((starts[-1] + 500.0, 25.0))        # a new stall in the current path delays the prediction
    t_pred2, _ = sa.predict(starts[-1] + 600.0)
    assert t_pred2 == pytest.approx(t_pred + 25.0, abs=0.5)


# ------------------------------------------------------------------------------------------ controllers
def _cfg():
    return ControllerConfig(speed=200, size=50.0)


def test_registry_and_tuned_knobs():
    for name in ("lead_sa", "jpf_sa"):
        assert name in registry.available()
    tuned = registry.load_tuned()
    c = registry.make("lead_sa", profile="s_relaxed", tuned=tuned)
    assert isinstance(c, StallAwareLeadController) and c.name == "lead_sa"
    lead_nom = tuned["lead"]["nominal"]
    assert c.predictor.order == lead_nom["order"] and c.gate_px == pytest.approx(lead_nom["gate_px"])
    j = registry.make("jpf_sa", profile="nominal", tuned=tuned)
    assert isinstance(j, StallAwareJPF) and isinstance(j.base, StallAwareLeadController) and j.base.reanchor
    j.reset(_cfg())
    assert j.det is j.base.stall  # one detector, shared


def test_jpf_sa_equals_jpf_when_no_stall_occurs():
    """A stall-free stream (straight run then a clean turn; no detector event, no re-anchor): identical commands."""
    pk, _ = synth_packets([], dur_ms=3000.0, turn_every=150)
    a, b = registry.make("jpf"), registry.make("jpf_sa")
    a.reset(_cfg())
    b.reset(_cfg())
    t_cmd = 5.0
    for t, x, y in pk:
        for c in (a, b):
            c.observe(int(t * 1000), x, y, 0, 0, False, False)
        while t_cmd <= t:
            ca, cb = a.command(int(t_cmd * 1000)), b.command(int(t_cmd * 1000))
            assert ca == cb, t_cmd
            t_cmd += 5.5
    assert not b.det.events and b.base.n_reanchor == 0
    d = b.diagnostics()
    assert d["stall_active"] == 0.0 and d["stalls_in_current_path_ms"] == 0.0
    assert all(k in d for k in STALL_DIAG_KEYS)


def test_lead_sa_holds_on_a_long_stall():
    pk, _ = synth_packets([(1500.0, 150.0)], dur_ms=2500.0)
    c = registry.make("lead_sa")
    c.reset(_cfg())
    for t, x, y in pk:
        c.observe(int(t * 1000), x, y, 0, 0, False, False)
        c.command(int(t * 1000) + 300)
    assert c.n_hold >= 1 and c.stall.n_active_episodes >= 1


# ------------------------------------------------------------------------------------------ SAC features
def test_stall_feature_block_is_optional_and_appended():
    base = FeatureConfig()
    f0 = ExtraFeatures(2, base)
    f1 = ExtraFeatures(2, FeatureConfig(jpf_diag=True, stall_diag=True))
    assert f1.dim == f0.dim + len(JPF_FEATURE_NAMES) + len(STALL_FEATURE_NAMES)
    names = f1.feature_names()
    assert names[-len(STALL_FEATURE_NAMES):] == list(STALL_FEATURE_NAMES)
    assert names[-len(STALL_FEATURE_NAMES) - len(JPF_FEATURE_NAMES):-len(STALL_FEATURE_NAMES)] == \
        list(JPF_FEATURE_NAMES)  # the jpf block keeps its place and order
    assert FeatureConfig.from_dict({"stall_diag": True}).stall_diag and not FeatureConfig.from_dict({}).stall_diag


@pytest.mark.parametrize("base,valid", [("jpf_sa", 1.0), ("jpf", 0.0)])
def test_stall_block_in_the_env(base, valid):
    from chase.rl.residual import EnvSpec, build_env

    with open(REPO / "configs" / "sac_residual_jpf.yaml") as fh:
        cfg = yaml.safe_load(fh)
    e = copy.deepcopy(cfg["env"])
    e.update(n_envs=2, base=base, profile_mix=None, cells=[[200, 50]], cell_weights=None)
    e["features"] = dict(e.get("features") or {}, stall_diag=True)
    env = build_env(EnvSpec.from_dict(e), 2, "s_heavy")
    k = len(STALL_FEATURE_NAMES)
    names = env.features.feature_names()
    assert list(STALL_FEATURE_NAMES) == [n for n in names if n in STALL_FEATURE_NAMES]
    obs, _ = env.reset(seed=7)
    x = None
    for _ in range(400):
        obs, *_ = env.step(np.zeros((2, 2), np.float32))
        assert np.isfinite(obs).all()
    x = env.features.base(env.state) if hasattr(env.features, "base") else env.features(env.state)
    i0 = names.index(STALL_FEATURE_NAMES[0])
    blk = x[:, i0:i0 + k]
    assert np.all(blk[:, 4] == valid)
    if valid == 0.0:
        assert np.all(blk == 0.0)
    assert np.all(np.abs(blk) <= 10.0)
