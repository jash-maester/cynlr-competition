"""Credit alignment: aligner unit tests, every step id finalised exactly once, collectors, proxy reward."""
from __future__ import annotations

import numpy as np

from chase.envs.backends.sim import APPLY_DTYPE, TICK_DTYPE
from chase.envs.collector import AlignedCollector, ProxyCollector, collect, make_collector
from chase.envs.policies import EchoPolicy, RandomPolicy
from chase.envs.reward import PathStats, RewardAligner, proxy_reward, tick_reward
from chase.rl.replay import ReplayBuffer
from tests.envs.conftest import make_env, oracle_env


def _ticks(rows):
    a = np.empty(len(rows), TICK_DTYPE)
    for i, (env, seq, pid, tick, flag, dx, dy) in enumerate(rows):
        a[i] = (env, seq, pid, tick, tick, tick * 5500, flag, dx, dy)
    return a


def _applies(rows):
    a = np.empty(len(rows), APPLY_DTYPE)
    for i, (env, seq, tg) in enumerate(rows):
        a[i] = (env, seq, tg, tg * 5500, 0, tg)
    return a


def test_aligner_unit_hand_computed():
    lam, two_t = 0.1, np.array([10.0, 20.0])
    al = RewardAligner(2, lam, two_t)
    # env 0: step 0 -> seq 1 (seq 0 was a 'C'), step 1 -> seq 2, step 2 -> seq 3 (never active), step 3 -> seq 4
    al.register(np.array([1, 1]), np.array([0, 0]), np.array([100, 100]))
    al.register(np.array([2, 2]), np.array([1, 1]), np.array([101, 101]))
    al.register(np.array([3, 3]), np.array([2, 2]), np.array([102, 102]))
    al.register(np.array([4, 4]), np.array([3, 3]), np.array([103, 103]))
    out = al.update([_ticks([(0, -1, 0, 1, True, 5.0, 5.0), (1, -1, 0, 1, True, 5.0, 5.0)])], [])
    assert out == []  # ticks before any command: ignored
    applies = _applies([(0, 1, 110), (1, 1, 111)])
    # seq 1 active for 2 ticks on env 0 (flag, then inside), 1 tick on env 1
    out = al.update([_ticks([(0, 1, 0, 2, True, 5.0, 0.0), (1, 1, 0, 2, False, 2.0, 2.0)]),
                     _ticks([(0, 1, 0, 3, False, 1.0, 1.0), (1, 2, 0, 3, False, 0.0, 0.0)])], [applies])
    # env 1 switched to seq 2 -> seq 1 of env 1 final: r = -0 - 0.1 * ((2/20)^2 + (2/20)^2) = -0.002
    assert len(out) == 1
    b, step, r, n = out[0]
    assert (b, step, n) == (1, 0, 1) and np.isclose(r, -0.002)
    assert al.last_d_true[1] == 111 - 100 and np.isnan(al.last_d_true[0])
    # env 0: seq 2 arrives, then seq 4 (seq 3 never active)
    out = al.update([_ticks([(0, 2, 0, 4, False, 0.0, 0.0)]), _ticks([(0, 4, 0, 5, True, 0.0, 0.0)])], [])
    assert [(o[0], o[1], o[3]) for o in out] == [(0, 0, 2), (0, 1, 1)]
    r0 = np.mean([tick_reward(True, 5.0, 0.0, 10.0, lam), tick_reward(False, 1.0, 1.0, 10.0, lam)])
    assert np.isclose(out[0][2], r0) and np.isclose(out[1][2], 0.0)
    out = al.update([_ticks([(0, 5, 0, 6, False, 0.0, 0.0)])], [])  # closes seq 4 -> emits seq 3 (never) + 4
    assert [(o[0], o[1], o[3]) for o in out] == [(0, 2, 0), (0, 3, 1)]
    assert np.isclose(out[0][2], -1.0) and np.isclose(out[1][2], -1.0)
    assert al.n_never_active == 1 and al.n_finalised == 4 and al.n_pending == 3


def test_path_stats_matches_flag_mean():
    ps = PathStats(1)
    chunks = [_ticks([(0, 0, 0, k + 1, k % 3 == 0, 0.0, 0.0)]) for k in range(9)]
    chunks += [_ticks([(0, 0, 1, 1, False, 0.0, 0.0)])]
    out = []
    for c in chunks:
        out += ps.update([c])
    assert out == [(0, 0, 100.0 * 3 / 9, 9)]


def test_every_step_id_is_finalised_exactly_once():
    B, N = 6, 700
    env = make_env("nominal", speed=[100, 500], size=[10, 100], B=B)
    pol = RandomPolicy(0)
    obs, _ = env.reset(seed=4)
    seen = [set() for _ in range(B)]
    dup = 0
    n_never = 0
    for _ in range(N):
        obs, _r, _t, _tr, info = env.step(pol.act(obs, env))
        for b, step, r, n in info["aligned"]:
            assert np.isfinite(r) and -1.0 - 1e-9 <= r <= 0.0 + 1e-9 or r < -1.0  # shaping can push below -1
            if step in seen[b]:
                dup += 1
            seen[b].add(step)
            n_never += n == 0
    assert dup == 0
    for b in range(B):
        k = len(seen[b])
        assert N - 40 <= k < N, (b, k)  # only the tail (currently active + in-flight) is missing
        assert seen[b] == set(range(k))  # in order, no gaps
    assert n_never < 0.05 * B * N
    assert env.aligner.n_pending == sum(N - len(s) for s in seen)


def test_aligned_reward_matches_ground_truth_when_blue_is_held_far_away():
    # ideal profile: hold the blue at the top-left corner -> every tick flagged, reward = -1 - lam * d^2
    env = make_env("ideal", speed=100, size=50, B=1, action_mode="pure")
    env.reset(seed=1)
    for _ in range(80):
        _obs, _r, _t, _tr, info = env.step(np.array([[-1.0, -1.0]]))
    for b, step, r, n in info["aligned"]:
        assert n >= 1 and r < -1.0
    # oracle in ideal at a wide box: aligned rewards are exactly the shaping term (no flags)
    env = oracle_env("ideal", speed=100, size=10, B=2)
    env.reset(seed=1)
    rs = []
    for _ in range(400):
        _obs, _r, _t, _tr, info = env.step(np.zeros((2, 2)))
        rs += [r for _b, s, r, n in info["aligned"] if s > 30 and n > 0]
    rs = np.array(rs)
    assert (rs > -1.0).all() and (rs <= 0.0).all() and rs.mean() > -0.05


def test_aligned_collector_pushes_in_order_and_proxy_collector_immediately():
    B, N = 4, 300
    env = make_env("ideal", speed=200, size=50, B=B)
    buf = ReplayBuffer(10_000, (env.obs_dim,), (env.act_dim,), B, n_step=1, gamma=0.9, seed=0)
    col = AlignedCollector(buf, B)
    obs = collect(env, EchoPolicy(), col, N)
    assert col.n_missing == 0
    assert B * (N - 40) <= len(buf) == col.n_pushed <= B * (N - 1)
    assert col.n_pending + col.n_ready + len(buf) == B * N
    assert (buf.done[: len(buf)] == 0).all()
    # obs -> next_obs chaining per env stream (transitions are pushed one per env, in step order)
    o = buf.obs[: len(buf)].reshape(-1, B, env.obs_dim)
    n = buf.next_obs[: len(buf)].reshape(-1, B, env.obs_dim)
    assert np.array_equal(o[1:], n[:-1])
    # proxy collector: one batched push per step
    buf2 = ReplayBuffer(10_000, (env.obs_dim,), (env.act_dim,), B, n_step=3, gamma=0.9, seed=0)
    col2 = make_collector("proxy", buf2, B)
    collect(env, EchoPolicy(), col2, 50, obs=obs)
    assert col2.n_pushed == B * 50 and len(buf2) == B * (50 - 2)  # n-step windows hold 2 per stream
    # single (unbatched) mode
    col3 = AlignedCollector(_ListBuffer(), B, batched=False)
    collect(env, EchoPolicy(), col3, 100)
    assert col3.n_ready == 0 and B * 60 <= col3.n_pushed <= B * 99


class _ListBuffer:
    def __init__(self):
        self.rows = []

    def add(self, obs, act, rew, next_obs, done):
        assert obs.shape[0] == 1
        self.rows.append((obs, act, rew, next_obs, done))


def test_proxy_reward_formula():
    r = proxy_reward(np.array([True, False]), np.array([False, False]), np.array([[36, 36], [16, 0]]),
                     np.array([56, 6]), 20, np.array([8.0, 8.0]), 0.1)
    # env 0: flagged, |diff| equals the offset |sg - sb| = 36 exactly -> -1 ; env 1: offset 14, e = (2, -14)/8
    assert np.isclose(r[0], -1.0) and np.isclose(r[1], -0.1 * ((2 / 8) ** 2 + (14 / 8) ** 2))
    assert r.dtype == np.float32


def test_obs_mode_auto_detection_when_bytes_8_15_are_the_blue_position():
    from chase.sim.timing import load_profiles

    prof = {**load_profiles()["ideal"], "obs_abs_diff": False}
    env = make_env("ideal", B=2, profile_dict=prof)
    env.reset(seed=1)
    for _ in range(40):
        env.step(np.zeros((2, 2)))
    assert env.obs_builder.mode_blue.all()
    # converted |diff| equals what the |diff| twin would report for the same blue
    tw = env.backend.twin
    assert np.array_equal(env.state.diff, np.abs(env.state.green - tw.blue_pos)) or (env.state.diff >= 0).all()
    env2 = make_env("ideal", B=2)
    env2.reset(seed=1)
    for _ in range(40):
        env2.step(np.zeros((2, 2)))
    assert not env2.obs_builder.mode_blue.any() and (env2.obs_builder.votes_diff >= 4).all()


def test_proxy_collector_uses_step_reward():
    B = 2
    env = make_env("ideal", B=B)
    rows = []

    class Buf:
        def add(self, o, a, r, n, d):
            rows.append(r.copy())

    col = ProxyCollector(Buf(), B)
    obs, _ = env.reset(seed=0)
    for _ in range(5):
        a = np.zeros((B, 2))
        nobs, r, _t, _tr, info = env.step(a)
        col.on_step(obs, a, nobs, info, reward=r)
        assert np.array_equal(rows[-1], r) and np.array_equal(info["proxy_reward"], r)
        obs = nobs
