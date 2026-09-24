"""SIM-5 tests for VecTwin / SingleTwin (chase/sim/core.py)."""
from __future__ import annotations

import numpy as np
import pytest

from chase.sim import bounds, core, path
from chase.sim.core import KIND_C, KIND_P, MS, SingleTwin, VecTwin, load_spec
from chase.sim.timing import load_profiles

SPEC = load_spec("configs/spec.yaml")
PROFILES = load_profiles("configs/sim_profiles.yaml")
IDEAL = PROFILES["ideal"]
UI_US = int(IDEAL["ui_tick"] * MS)          # 5500
TX_US = int(IDEAL["tx_period"] * MS)        # 6500
REFRESH_US = int(IDEAL["tx_snapshot_refresh"] * MS)
NET_US = int(IDEAL["net_one_way_median"] * MS)
FLOOR_US = int(IDEAL["rx_apply_floor"] * MS)
IDLE_US = int(IDEAL["rx_idle_timeout"] * MS)
INSET = SPEC["geometry"]["clamp_margin"]["value"]
W = SPEC["geometry"]["pane_w"]["value"]
H = SPEC["geometry"]["pane_h"]["value"]


def line_path(rng, last_pos, n, p):
    """Known path: x = 100 + i, y = 200 + 2i for i = 0 .. 3n-2 (well inside the box)."""
    i = np.arange(3 * n - 1, dtype=np.float64)
    return np.stack([100 + i, 200 + 2 * i], axis=1)


def const_path(rng, last_pos, n, p):
    return np.tile(np.array([[500.0, 400.0]]), (3 * n - 1, 1))


@pytest.fixture
def line(monkeypatch):
    monkeypatch.setattr(core.path, "generate_path", line_path)


@pytest.fixture
def const(monkeypatch):
    monkeypatch.setattr(core.path, "generate_path", const_path)


def run_until(tw, pred, limit=20_000):
    for _ in range(limit):
        p = tw.next_packet()
        if pred(tw, p):
            return p
    raise AssertionError("predicate never satisfied")


# --------------------------------------------------------------------------------------------- (1) ticks + lag
def test_green_advances_one_point_per_tick_and_packet_lags_by_snapshot_schedule(line):
    tw = VecTwin(2, SPEC, IDEAL, seed=0, speed=100, size=50)
    assert tw.plen.tolist() == [299, 299]
    # reference snapshot schedule of the app: at each TX time t, refresh iff t - t_last >= REFRESH; the packet
    # carries the snapshot taken at the refresh *before* the latest one.
    t_last, t_prev_ref = 0, None
    for k_tx in range(1, 151):
        p = tw.next_packet()
        t_tx = k_tx * TX_US
        assert (tw.t_tx_last == t_tx).all()
        assert (p.t_us == t_tx + NET_US).all()
        if t_tx - t_last >= REFRESH_US:
            t_prev_ref, t_last = t_last, t_tx
        # ground truth: tick m at m*UI_US shows path[m] = (100+m, 200+2m)
        m = int(p.t_us[0] // UI_US)
        assert (tw.ticks == m).all() and (tw.idx == m + 1).all()
        assert tw.green_pos[0].tolist() == [100 + m, 200 + 2 * m]
        # packet green = green at the previous refresh time (0,0 before any tick was drawn)
        if t_prev_ref is None or t_prev_ref == 0:
            exp = [0, 0]
        else:
            mm = t_prev_ref // UI_US
            exp = [100 + mm, 200 + 2 * mm]
        assert [int(p.gx[0]), int(p.gy[0])] == exp, f"packet {k_tx}: t_tx={t_tx} t_prev_ref={t_prev_ref}"
        assert (tw.t_snap_prev == (t_prev_ref or 0)).all()
        # bytes 8-15: |diff| against the fresh blue (still (0,0)); flags fresh
        assert int(p.f8[0]) == abs(exp[0] - int(tw.blue_pos[0, 0]))
        assert int(p.f9[0]) == abs(int(tw.blue_pos[0, 1]) - exp[1])
        assert bool(p.ex[0]) == bool(tw.ex[0]) and bool(p.ey[0]) == bool(tw.ey[0])
    assert t_prev_ref is not None and t_prev_ref > 0  # the schedule actually exercised the lag
    assert TX_US * 6 == t_last - t_prev_ref  # 36 ms refresh checked every 6.5 ms -> every 6th packet


# --------------------------------------------------------------------------------------------- (2) commands
def test_command_lands_at_expected_tick_and_is_logged(line):
    tw = VecTwin(1, SPEC, IDEAL, seed=0, speed=100, size=50)
    p = tw.next_packet()
    t_send = int(p.t_us[0]) + 300
    seq = tw.send_command(np.array([640]), np.array([480]), np.array([t_send]))
    assert seq.tolist() == [0]
    t_arr = t_send + NET_US
    assert tw.t_rx_free[0] == 0 and t_arr < IDLE_US  # RX is inside its first blocking read -> applied on arrival
    run_until(tw, lambda tw, p: p.t_us[0] > t_arr + 1)
    log = tw.drain_applied_log()
    assert len(log) == 1
    assert log["t_apply_us"][0] == t_arr
    assert log["kind"][0] == KIND_P and log["seq"][0] == 0 and log["path_id"][0] == 0
    assert log["idx"][0] == t_arr // UI_US == log["ticks"][0]  # index of the green displayed at that moment
    assert tw.blue_pos[0].tolist() == [640, 480]
    assert tw.drain_applied_log().size == 0
    # two back-to-back commands: the second waits for the RX apply floor
    t_send = int(tw.t_now[0])
    tw.send_command(np.array([-50]), np.array([700]), np.array([t_send]))
    tw.send_command(np.array([9999]), np.array([-1]), np.array([t_send]))
    t1 = max(t_send + NET_US, t_arr + FLOOR_US)  # RX free again at t_arr + floor
    t2 = t1 + FLOOR_US
    run_until(tw, lambda tw, p: p.t_us[0] > t2 + 1)
    log = tw.drain_applied_log()
    assert log["t_apply_us"].tolist() == [t1, t2]
    assert log["seq"].tolist() == [1, 2]
    assert tw.blue_pos[0].tolist() == [W - INSET, INSET]  # clamped to the inset box (upper limit coerced)
    # ideal profile: no idle jump, so the blue stays put when the client goes quiet
    for _ in range(50):
        tw.next_packet()
    assert tw.blue_pos[0].tolist() == [W - INSET, INSET]
    assert tw.n_idle_events[0] > 0


def test_idle_jump_and_abs_diff_toggle(line):
    prof = {**IDEAL, "rx_idle_jump": True, "obs_abs_diff": False}
    tw = VecTwin(1, SPEC, prof, seed=0, speed=100, size=50)
    p = tw.next_packet()
    tw.send_command(np.array([300]), np.array([300]), p.t_us)
    t0 = int(p.t_us[0])
    run_until(tw, lambda tw, p: p.t_us[0] > t0 + FLOOR_US and tw.blue_pos[0, 0] == 300)
    p = run_until(tw, lambda tw, p: p.f8[0] == 300 and p.f9[0] == 300)  # bytes 8-15 = blue position
    t_quiet = int(tw.t_rx_free[0]) + IDLE_US
    run_until(tw, lambda tw, p: p.t_us[0] > t_quiet + 1)
    assert tw.blue_pos[0].tolist() == [0, 0]  # 30 ms without a header -> jump to the origin


# --------------------------------------------------------------------------------------------- (3) Error %
def test_error_pct_matches_hand_computation(const):
    tw = VecTwin(1, SPEC, IDEAL, seed=0, speed=100, size=50)
    sg = int(bounds.green_size(50.0))
    assert tw.sg[0] == sg == 28
    target = np.array([500 + sg - 20, 400 + sg - 20])
    assert tw.oracle_target(tw.t_now + 10 * UI_US)[0].tolist() == target.tolist()
    p = tw.next_packet()
    tw.send_command(target[:1], target[1:], p.t_us)
    run_until(tw, lambda tw, p: tw.ticks[0] >= 150)
    log = tw.drain_applied_log()
    t_apply = int(log["t_apply_us"][0])
    n_err = t_apply // UI_US  # ticks scored with blue at (0,0) (a tick at exactly t_apply is scored first)
    assert n_err > 0
    assert int(tw.err_cnt[0]) == n_err
    assert tw.error_pct()[0] == pytest.approx(100.0 * n_err / int(tw.ticks[0]))
    # now hold the blue far away: every tick after the move is an error
    tw.send_command(np.array([100]), np.array([100]), tw.t_now)
    run_until(tw, lambda tw, p: tw.ticks[0] >= 280)
    t2 = int(tw.drain_applied_log()["t_apply_us"][0])
    ticks_ok = t2 // UI_US - n_err
    ticks = int(tw.ticks[0])
    assert int(tw.err_cnt[0]) == ticks - ticks_ok
    assert tw.error_pct()[0] == pytest.approx(100.0 * (ticks - ticks_ok) / ticks)
    # the counters reset at the end of the path (idx > last with the strict end test -> 3n-2 = 298 ticks)
    run_until(tw, lambda tw, p: tw.path_id[0] == 1)
    assert tw.ticks[0] <= 2 and tw.err_cnt[0] <= 2


def test_flags_agree_with_bounds_module_at_the_tolerance_edge(const):
    tw = VecTwin(1, SPEC, IDEAL, seed=0, speed=300, size=50)
    T = float(bounds.tolerance(300.0, 50.0, core.spec_values(SPEC["scoring"])))
    tw.next_packet()
    edge = int(np.floor(2 * T))  # |dx| on Pb up to < 2T is inside (strict)
    blue = np.array([500 + tw.sg[0] - 20 + edge, 400 + tw.sg[0] - 20 - edge])
    tw.send_command(blue[:1], blue[1:], tw.t_now)
    run_until(tw, lambda tw, p: tw.blue_pos[0, 0] == blue[0] and tw.ticks[0] > 40)
    ex, ey = bounds.flags(tw.green_pos, tw.blue_pos, tw.sg, 20, tw.T, True)
    assert bool(tw.ex[0]) == bool(ex[0]) and bool(tw.ey[0]) == bool(ey[0])
    assert not tw.ex[0] and not tw.ey[0]


# --------------------------------------------------------------------------------------------- (4) junctions
def test_new_path_starts_at_previous_last_green(monkeypatch):
    calls = []
    real = path.generate_path

    def rec(rng, last_pos, n, p):
        calls.append((tuple(int(v) for v in last_pos), n))
        return real(rng, last_pos, n, p)

    monkeypatch.setattr(core.path, "generate_path", rec)
    tw = VecTwin(1, SPEC, IDEAL, seed=3, speed=100, size=50)
    assert calls == [((0, 0), 100)]  # very first path: Last Position = (0,0)
    path1 = tw.paths[0, : tw.plen[0]].copy()
    last_green = np.clip(np.rint(path1[-1]), INSET, [W - INSET, H - INSET]).astype(int)
    seen_junction = []
    t_ui_before = None
    for _ in range(400):
        tw.next_packet()
        if tw.path_id[0] == 0:
            t_ui_before = int(tw.t_ui[0])
        if tw.junction[0]:
            seen_junction.append((int(tw.path_id[0]), int(tw.ticks[0]), tw.green_pos[0].tolist()))
        if tw.path_id[0] == 1 and tw.ticks[0] >= 3:
            break
    assert len(calls) == 2 and calls[1] == (tuple(last_green), 100)
    assert tw.n_ticks_total[0] == 298 + int(tw.ticks[0])  # strict end test: path[1..3n-2] all drawn
    path2 = tw.paths[0, : tw.plen[0]]
    first_green = np.clip(np.rint(path2[1]), INSET, [W - INSET, H - INSET]).astype(int).tolist()  # idx starts at 1
    assert seen_junction[0][:2] == (0, 1)  # the first tick of the episode is a junction too
    j1 = [j for j in seen_junction if j[0] == 1]
    assert len(j1) == 1 and j1[0][1] == 1 and j1[0][2] == first_green
    assert t_ui_before is not None


def test_learning_mode_ping_pongs_on_the_same_path(line, monkeypatch):
    n_gen = [0]
    orig = core.path.generate_path

    def counting(rng, last_pos, n, p):
        n_gen[0] += 1
        return orig(rng, last_pos, n, p)

    monkeypatch.setattr(core.path, "generate_path", counting)
    tw = VecTwin(1, SPEC, IDEAL, seed=0, speed=100, size=50, mode="learning")
    xs, ids, fwds = [], [], []
    for _ in range(1000):  # ~6.5 s: forward, backward, forward
        tw.next_packet()
        xs.append(int(tw.green_pos[0, 0]))
        ids.append(int(tw.path_id[0]))
        fwds.append(bool(tw.fwd[0]))
    assert n_gen[0] == 1  # never regenerated
    assert max(ids) >= 2 and not all(fwds)
    x = np.array(xs)
    d = np.diff(x)
    assert (d[: 100] >= 0).all() and 398 in xs  # first pass forward reaches the last point
    i_top = int(np.argmax(x))
    down = d[i_top: i_top + 150]
    assert (down <= 0).all() and (down < 0).any()  # then backward on the same points
    assert x.min() >= 100 and x.max() == 398
    # counters reset at every reversal
    turn = ids.index(1)
    assert tw.ticks[0] <= 400 and ids[turn] == 1 and xs[turn] <= 398


def test_learning_mode_with_non_strict_end_test(line):
    prof = {**IDEAL, "end_test_strict": False}
    tw = VecTwin(1, SPEC, prof, seed=0, speed=100, size=50, mode="learning")
    xs = []
    for _ in range(700):
        tw.next_packet()
        xs.append(int(tw.green_pos[0, 0]))
    assert max(xs) == 398  # idx >= last ends the forward pass before path[last]; the backward pass shows it
    x = np.array(xs)
    assert (np.diff(x[: np.argmax(x)]) >= 0).all()


# --------------------------------------------------------------------------------------------- (5) determinism
def _stream(seed, n=300, B=6, profile="harsh"):
    tw = VecTwin(B, SPEC, PROFILES[profile], seed=seed)
    pol = np.random.default_rng(99)
    out = []
    for _ in range(n):
        p = tw.next_packet()
        out.append(np.stack([p.t_us, p.gx, p.gy, p.f8, p.f9, p.ex, p.ey], axis=1))
        tw.send_command(pol.integers(0, 1600, B), pol.integers(0, 1200, B), p.t_us + tw.client_delay_us())
        if pol.random() < 0.05:
            tw.send_config(pol.integers(100, 501, B), pol.uniform(10, 100, B), p.t_us)
    log = tw.drain_applied_log()
    return np.concatenate(out), log, tw.green_pos.copy(), tw.blue_pos.copy(), tw.err_cnt.copy()


def test_same_seed_identical_packet_streams():
    a = _stream(42)
    b = _stream(42)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    c = _stream(43)
    assert not np.array_equal(a[0], c[0])


# --------------------------------------------------------------------------------------------- (6) harsh run
def test_harsh_profile_runs_and_rates_match_config():
    B, n = 16, 700  # 11200 packets
    tw = VecTwin(B, SPEC, PROFILES["harsh"], seed=7)
    pol = np.random.default_rng(1)
    n_cmd = 0
    for _ in range(n):
        p = tw.next_packet()
        assert (p.t_us > 0).all() and np.all(np.diff(p.t_us) >= -10**9)
        tw.send_command(pol.integers(-100, 2000, B), pol.integers(-100, 1300, B), p.t_us + tw.client_delay_us())
        n_cmd += B
    assert tw.n_pkts_overflow.sum() == 0 and tw.n_cmds_overflow.sum() == 0
    log = tw.drain_applied_log()
    assert (log["kind"] == KIND_P).all() and (log["ticks"] >= 0).all()
    ticks = int(tw.n_ticks_total.sum())
    sent = int(tw.n_pkts_sent.sum())
    assert ticks > 5000 and sent > 0.9 * B * n  # delivered = sent - dropped + dup - in flight
    stall_rate = tw.n_stalls.sum() / ticks
    drop_rate = tw.n_pkts_dropped.sum() / sent
    dup_rate = tw.n_pkts_dup.sum() / sent
    cmd_drop_rate = tw.n_cmds_dropped.sum() / n_cmd
    h = PROFILES["harsh"]
    assert 0.5 * h["stall_prob"] < stall_rate < 2.0 * h["stall_prob"], stall_rate
    assert 0.5 * h["obs_drop_p"] < drop_rate < 2.0 * h["obs_drop_p"], drop_rate
    assert 0.5 * h["obs_dup_p"] < dup_rate < 2.0 * h["obs_dup_p"], dup_rate
    assert 0.5 * h["cmd_drop_p"] < cmd_drop_rate < 2.0 * h["cmd_drop_p"], cmd_drop_rate
    # applied commands = sent - dropped - still queued
    assert len(log) == n_cmd - int(tw.n_cmds_dropped.sum()) - int(tw.cq_count.sum())
    # geometry / semantics randomised per env
    assert (tw.pane_w >= 1200).all() and (tw.pane_w <= 1900).all()
    assert (tw.blue_pos[:, 0] >= INSET).all() and (tw.blue_pos[:, 0] <= tw.pane_w - INSET).all()
    assert tw.tp["strict_cmp"].dtype == bool
    # partial reset keeps the other envs going
    mask = np.zeros(B, bool)
    mask[:4] = True
    keep = tw.t_now[4:].copy()
    tw.reset(mask)
    assert (tw.t_now[:4] == 0).all() and np.array_equal(tw.t_now[4:], keep)
    p = tw.next_packet()
    assert (p.t_us[:4] < 100 * MS).all() and (p.t_us[4:] > keep).all()


# --------------------------------------------------------------------------------------------- config + oracle
def test_send_config_changes_size_immediately_and_speed_only_next_path(line):
    tw = VecTwin(2, SPEC, IDEAL, seed=0, speed=100, size=50)
    T0 = tw.T.copy()
    p = tw.next_packet()
    tw.send_config(np.array([300, 300]), np.array([100.0, 100.0]), p.t_us)
    run_until(tw, lambda tw, p: tw.sg[0] == 56)
    assert (tw.sg == 56).all() and (tw.T < T0).all() and (tw.speed == 300).all()
    assert (tw.n == 100).all() and (tw.n_next == 100).all()  # tcp_speed_regenerates = False in ideal
    log = tw.drain_applied_log()
    assert (log["kind"] == KIND_C).all() and len(log) == 2
    prof = {**IDEAL, "tcp_speed_regenerates": True}
    tw = VecTwin(1, SPEC, prof, seed=0, speed=100, size=50)
    p = tw.next_packet()
    tw.send_config(np.array([200]), np.array([50.0]), p.t_us)
    run_until(tw, lambda tw, p: tw.speed[0] == 200)
    assert tw.n[0] == 100 and tw.n_next[0] == 200
    run_until(tw, lambda tw, p: tw.path_id[0] == 1)
    assert tw.n[0] == 200 and tw.plen[0] == 3 * 200 - 1


def test_oracle_target_predicts_future_green(line):
    tw = VecTwin(1, SPEC, IDEAL, seed=0, speed=100, size=50)
    for _ in range(20):
        tw.next_packet()
    for lead in (0, 3000, 5500, 40_000, 77_123):
        t = tw.t_now + lead
        m = int(t[0] // UI_US)
        exp = np.array([100 + m, 200 + 2 * m]) + tw.sg[0] - 20
        assert tw.oracle_target(t)[0].tolist() == exp.tolist(), lead
    # holds the last point beyond the end of the current path
    far = tw.oracle_target(tw.t_now + 10_000 * UI_US)[0]
    assert far.tolist() == (np.array([398, 796]) + tw.sg[0] - 20).tolist()


def test_obs_noise_is_rounded_gaussian(line):
    prof = {**IDEAL, "obs_noise_sigma": 1.0}
    tw = VecTwin(4, SPEC, prof, seed=5, speed=100, size=50)
    diffs = []
    for _ in range(200):
        p = tw.next_packet()
        diffs.append(p.gx - tw.snap_prev[:, 0])
    d = np.concatenate(diffs)
    assert d.dtype.kind == "i" and d.std() > 0.5 and abs(d.mean()) < 0.3


# --------------------------------------------------------------------------------------------- SingleTwin
def test_single_twin_adapter(line):
    st = SingleTwin(SPEC, IDEAL, seed=0, speed=100, size=50)
    t_tx = st.next_tx_time_us
    assert t_tx == TX_US
    st.advance_to(t_tx)
    gx, gy, f8, f9, ex, _ey = st.packet_fields()
    assert (gx, gy, f8, f9) == (0, 0, 0, 0) and isinstance(ex, bool)
    assert st.next_tx_time_us == 2 * TX_US
    st.apply_command(600, 500)
    st.advance_to(t_tx + 1)
    assert st.twin.blue_pos[0].tolist() == [600, 500]  # applied on arrival (RX inside its blocking read)
    st.apply_command(700, 500)
    st.advance_to(t_tx + FLOOR_US - 1)
    assert st.twin.blue_pos[0].tolist() == [600, 500]  # second one waits for the apply floor
    st.advance_to(t_tx + FLOOR_US + 1)
    assert st.twin.blue_pos[0].tolist() == [700, 500]
    st.apply_config(300, 100.0)
    st.advance_to(t_tx + 3 * FLOOR_US)
    assert st.twin.sg[0] == 56 and st.twin.speed[0] == 300
    # a full snapshot cycle later the packet carries a real green and the ticks are on schedule
    for _ in range(30):
        st.advance_to(st.next_tx_time_us)
    gx, gy, *_ = st.packet_fields()
    assert gx > 0 and gy > 0
    assert st.twin.ticks[0] == st.t_now_us // UI_US
    assert st.twin.pq_count[0] == 0
    st.advance_to(st.t_now_us - 1000)  # going backwards is a no-op
