"""delay.py: continuous-time models, snapshot clock, delay estimator and Smith wrapper on a stub app stream."""
from __future__ import annotations

import numpy as np
import pytest

from chase.classical.base import ControllerConfig
from chase.classical.delay import (
    DelayEstimator,
    SmithWrapper,
    SnapshotClock,
    choose_target,
    process_noise,
    transition,
)
from chase.classical.filters import KalmanPredictor

US = 1000


class StubApp:
    """Minimal replica of the app's timing (re/SPEC.md §5/§8) around a known continuous path ``path_fn(t_ms)``.

    UI ticks every ``tick`` ms draw ``round(path(t_k))``; TX iterations every ``tx`` ms refresh the snapshot when
    ``refresh`` ms have passed and send the *previous* snapshot with ``|g − b|``; a command sent at ``t_s`` is
    applied at ``t_s + delay`` and the blue is scored at every tick with ``|(g − b) + offset| < two_t``.
    Drive it with :meth:`run`: one command per packet, or a client command clock (``clock`` ms).
    """

    def __init__(self, path_fn, T_ms=2500.0, tick=5.5, tx=6.5, refresh=36.0, delay=0.1, net=0.1,
                 client=0.3, phase_tx=1.0, phase_ui=0.0):
        self.path_fn = path_fn
        self.tick, self.tx, self.refresh, self.delay, self.net, self.client = tick, tx, refresh, delay, net, client
        self.ticks = np.arange(phase_ui, T_ms, tick)
        self.g_drawn = np.array([np.rint(path_fn(tk)) for tk in self.ticks]).astype(int)
        self.txs = np.arange(phase_tx, T_ms, tx)

    def green_at(self, t):
        i = int(np.searchsorted(self.ticks, t, side="right") - 1)
        return self.g_drawn[max(i, 0)]

    def run(self, ctrl, clock=None, two_t=24.4, offset=None, t_start=600.0, box=(28, 28, 10**6, 10**6)):
        """``offset`` = Sg − Sb of the controller's config (default: read from ``ctrl.cfg``).  ``box``: the
        app's command clamp box (unbounded by default: the synthetic paths are not confined to a pane)."""
        if offset is None:
            offset = int(ctrl.cfg.sg) - 20
        cmds: list[tuple[float, int, int]] = []
        bases: list[tuple[float, np.ndarray]] = []
        snap_cur = snap_prev = np.array([0, 0])
        t_snap = -1e9
        t_next = None
        for ttx in self.txs:
            if ttx - t_snap >= self.refresh:
                snap_prev, snap_cur, t_snap = snap_cur, self.green_at(ttx), ttx
            b = np.array([0, 0])
            for ta, x, y in cmds:
                if ta <= ttx:
                    b = np.array([x, y])
            g = snap_prev
            f = np.abs(g - b)
            t_arr = ttx + self.net
            ctrl.observe(round(t_arr * US), int(g[0]), int(g[1]), int(f[0]), int(f[1]), False, False)
            if clock is None:
                sends = [t_arr + self.client]
            else:
                t_next = t_arr + self.client if t_next is None else t_next
                sends = []
                while t_next < t_arr + self.tx:
                    sends.append(t_next)
                    t_next += clock
            for ts in sends:
                x, y = ctrl.command(round(ts * US))
                x, y = int(np.clip(x, box[0], box[2])), int(np.clip(y, box[1], box[3]))
                cmds.append((ts + self.delay, x, y))
                last = getattr(ctrl, "last", None)
                base = np.array([last["base_x"], last["base_y"]], float) if last else np.array([x, y]) - offset
                bases.append((ts + self.delay, base))
        # scoring at ticks + along-track error of the active command's green estimate
        flagged = n = 0
        along = []
        for tk, gk in zip(self.ticks, self.g_drawn):
            if tk < t_start:
                continue
            b = np.array([0, 0])
            ba = None
            for (ta, x, y), (_, bb) in zip(cmds, bases):
                if ta <= tk:
                    b, ba = np.array([x, y]), bb
            n += 1
            flagged += bool(np.any(np.abs((gk - b) + offset) >= two_t))
            if ba is not None:
                v = (self.path_fn(tk + 1) - self.path_fn(tk - 1)) / 2
                u = v / max(np.linalg.norm(v), 1e-9)
                along.append((gk - ba) @ u)
        a = np.array(along)
        return {"err_pct": 100.0 * flagged / max(n, 1), "along_mean": float(a.mean()), "along_std": float(a.std()),
                "n_ticks": n, "n_cmds": len(cmds)}


def line(v=(0.5, 0.3), p0=(200.0, 300.0)):
    return lambda t: np.array(p0) + np.array(v) * t


def cubic(t):
    """A cubic in both axes (px, t in ms): |v| ≈ 0.6–1.2 px/ms and a curvature of ~1 px over the 65 ms
    horizon, comparable to a Speed 200–300 path."""
    return np.array([300 + 0.9 * t + 2e-4 * t**2 - 6e-8 * t**3, 400 + 0.4 * t - 1e-4 * t**2 + 2e-8 * t**3])


# --------------------------------------------------------------------------------------------- CT models
def test_transition_and_process_noise_match_the_closed_forms():
    dt = 7.0
    F = transition(3, dt)
    assert np.allclose(F, [[1, dt, dt**2 / 2], [0, 1, dt], [0, 0, 1]])
    Q = process_noise(3, dt, 2.0)
    assert np.allclose(Q, 2.0 * np.array([[dt**5 / 20, dt**4 / 8, dt**3 / 6],
                                          [dt**4 / 8, dt**3 / 3, dt**2 / 2],
                                          [dt**3 / 6, dt**2 / 2, dt]]))
    # semigroup: F(a) F(b) = F(a + b); Q symmetric PSD
    assert np.allclose(transition(4, 3.0) @ transition(4, 4.0), transition(4, 7.0))
    assert np.all(np.linalg.eigvalsh(process_noise(4, 5.0, 1.0)) >= -1e-12)


# --------------------------------------------------------------------------------------------- snapshot clock
def test_snapshot_clock_timestamps_and_refresh_estimate():
    clk = SnapshotClock(refresh_guess_ms=36.0, tick_guess_ms=5.5, valid_min=28)
    # uninitialised (0,0) snapshots are ignored, the first valid value is untimed
    assert clk.observe(0.0, 0, 0) == [] and clk.observe(6.5, 0, 0) == []
    assert clk.observe(13.0, 100, 100) == [] and clk.n_changes == 0
    out = []
    t = 13.0
    for k in range(1, 12):
        for _ in range(6):  # six packets per 39 ms refresh, the value changes on the first
            t += 6.5
            out += clk.observe(t, 100 + 20 * k, 100 + 10 * k)
    assert len(out) == 11 and clk.n_changes == 11
    assert clk.refresh_ms == pytest.approx(39.0)
    t_meas, pos = out[-1]
    assert pos == (100 + 20 * 11, 100 + 10 * 11)
    assert t_meas == pytest.approx(t - 5 * 6.5 - 39.0 - 2.75)  # first appearance − R̂ − tick/2
    # a value that stands still for a long time yields repeat samples one R̂ apart
    n0 = len(out)
    for _ in range(20):
        t += 6.5
        out += clk.observe(t, pos[0], pos[1])
    reps = out[n0:]
    assert len(reps) >= 2 and clk.n_repeats == len(reps)
    assert np.allclose(np.diff([r[0] for r in reps]), 39.0)
    assert clk.snapshot_age_ms(t) >= 39.0


def test_snapshot_clock_ignores_per_packet_noise():
    """Rounded Gaussian noise on the reported green (harsh profile) changes the value on most packets; only the
    refreshes (every 39 ms, jump = motion) may become samples, else R̂ collapses to the packet period."""
    rng = np.random.default_rng(0)
    clk = SnapshotClock(refresh_guess_ms=36.0, tick_guess_ms=5.5)
    t = 0.0
    n_out = 0
    for k in range(60):
        base = (100 + 8 * k, 100 + 5 * k)  # 8 px per refresh: a Speed-500-like motion
        for _ in range(6):
            t += 6.5
            g = (base[0] + round(rng.normal(0, 0.8)), base[1] + round(rng.normal(0, 0.8)))
            n_out += len(clk.observe(t, g[0], g[1]))
    assert 50 <= clk.n_changes <= 60 and n_out == clk.n_changes + clk.n_repeats
    assert clk.refresh_ms == pytest.approx(39.0, abs=1.0)
    assert 0.5 < clk.sigma_noise < 1.3 and clk.n_noise > 100


# --------------------------------------------------------------------------------------------- delay estimator
@pytest.mark.parametrize("delay,clock", [(0.1, None), (3.0, None), (0.1, 5.5), (3.0, 5.5), (7.0, 5.5)])
def test_delay_estimator_recovers_a_known_delay(delay, clock):
    """Per packet the apply instant is only known to lie in one 6.5 ms packet interval (d̂ within ±half of it);
    on a command clock the phase drifts and the interval intersection pins d̂ to < 1 ms."""

    class Echo:  # sends a moving command so consecutive commands differ
        def __init__(self):
            self.delay = DelayEstimator(prior_ms=3.0)
            self.g = np.zeros(2, int)
            self.last = None

        def observe(self, t_us, gx, gy, f8, f9, ex, ey):
            self.g[:] = (gx, gy)
            self.delay.observe(t_us / US, gx, gy, f8, f9)

        def command(self, t_us):
            _seq, x, y = self.delay.record_command(t_us / US, int(self.g[0]) + 10, int(self.g[1]) + 10)
            return x, y

    c = Echo()
    app = StubApp(line(), delay=delay)
    app.run(c, clock=clock, offset=-6)
    d = c.delay.diagnostics()
    assert d["n_delay_samples"] > 50 and d["n_stale"] == 0
    tol = 3.5 if clock is None else 1.0
    assert abs(d["d_hat_ms"] - delay) < tol
    if clock is not None:
        assert d["d_consistent"] == 1.0 and d["d_sigma_ms"] < 1.2
        assert abs(c.delay.send_interval_ms - clock) < 0.2


def test_delay_estimator_dithers_identical_commands_and_never_below_the_box():
    d = DelayEstimator(prior_ms=3.0, dither=True)
    d.set_box(45.0)
    s0, x0, _ = d.record_command(0.0, 100, 100)
    s1, x1, _ = d.record_command(6.5, 100, 100)  # no sample yet -> dithered
    assert (x0, x1) == (100, 101) and s1 == s0 + 1 and d.n_dithered == 1
    d2 = DelayEstimator(prior_ms=3.0, dither=True)
    d2.set_box(0.8)  # a 1 px dither would leave the box at (500, 10): never
    d2.record_command(0.0, 100, 100)
    assert d2.record_command(6.5, 100, 100)[1] == 100
    # identical commands are ambiguous: no delay sample, but the in-flight count does not grow without bound
    d3 = DelayEstimator(prior_ms=3.0, dither=False)
    for k in range(6):
        d3.record_command(6.5 * k, 100, 100)
        d3.observe(6.5 * k + 3.0, 50, 50, 50, 50)  # blue at (100, 100) = |g - b| with g = 50
    assert d3.n_samples == 1 and d3.n_ambiguous >= 4 and d3.inflight == 0
    # the blue vanished (idle jump): after stale_ms every command is assumed landed
    d4 = DelayEstimator(prior_ms=3.0, stale_ms=60.0)
    for k in range(12):
        d4.record_command(6.5 * k, 200 + k, 200)
        d4.observe(6.5 * k + 3.0, 50, 50, 50, 50)  # never matches
    assert d4.n_stale >= 1 and d4.inflight <= 2


def test_choose_target_is_rounding_for_one_component_and_tolerance_aware_for_a_mixture():
    m = np.array([[10.4, 20.6]])
    assert choose_target(m, np.array([[1.0, 1.0]]), np.ones(1), 2.0).tolist() == [10, 21]
    # two equally likely horizons 6 px apart, box ±2: the best integer sits at one component, not the mean
    means = np.array([[10.0, 0.0], [16.0, 0.0]])
    sig = np.full((2, 2), 0.3)
    t = choose_target(means, sig, np.array([0.5, 0.5]), 2.0)
    assert int(t[0]) in (10, 16)
    # with a wide box (±10) the mean is inside for both: the mean (or its neighbours) wins
    t = choose_target(means, sig, np.array([0.5, 0.5]), 10.0)
    assert 11 <= int(t[0]) <= 15


# --------------------------------------------------------------------------------------------- Smith wrapper
def test_smith_wrapper_forecasts_constant_acceleration_motion_at_the_scoring_time():
    a = np.array([0.002, -0.001])
    v0 = np.array([0.5, 0.3])
    p0 = np.array([100.0, 200.0])

    def pos(t):
        return p0 + v0 * t + 0.5 * a * t * t

    pred = KalmanPredictor("ca", q_px=0.1, r_px=0.05, r_time_ms=0.0)
    for t in np.arange(0.0, 400.0, 39.0):
        pred.update(t, pos(t))
    clk = SnapshotClock()
    dl = DelayEstimator(prior_ms=4.0)
    dl.d_hat_ms, dl.d_sigma_ms = 4.0, 0.5
    dl.send_interval_ms = 6.5
    sw = SmithWrapper(pred, dl, clk, tick_ms=5.5, n_delay_q=1, n_hold_q=1)
    t_send = pred.t_last + 20.0
    f = sw.forecast(t_send)
    t_tgt = t_send + 4.0 + 0.5 * 6.5
    assert f.t_target_ms == pytest.approx(t_tgt) and f.horizon_ms == pytest.approx(t_tgt - pred.t_last)
    assert np.allclose(f.mean, pos(t_tgt), atol=0.3)
    # the mixture version has the same centre and a wider along-track spread
    sw2 = SmithWrapper(pred, dl, clk, tick_ms=5.5, n_delay_q=4, n_hold_q=4)
    f2 = sw2.forecast(t_send)
    assert f2.means.shape == (16, 2) and np.allclose(f2.mean, pos(t_tgt), atol=0.5)
    assert np.all(f2.sigma > f2.sigmas.min(axis=0))  # between-component spread along the track
    base, _ = sw2.target(t_send, 24.4)
    assert np.all(np.abs(base - pos(t_tgt)) <= 1.0)


def test_controller_config_and_offset_convention():
    cfg = ControllerConfig(speed=500, size=100.0)
    assert cfg.sg == 56  # round_half_even(0.56 * 100)
    assert ControllerConfig(speed=100, size=10.0).sg == 6
