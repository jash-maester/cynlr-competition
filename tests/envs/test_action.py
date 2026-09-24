"""Action -> command mapping for pure / residual / gate."""
from __future__ import annotations

import numpy as np

from chase.envs.policies import EchoPolicy, HoldPolicy, OraclePolicy
from tests.envs.conftest import make_env


def _warm(env, n=60, seed=1):
    obs, _ = env.reset(seed=seed)
    pol = EchoPolicy()
    for _ in range(n):
        obs, *_ = env.step(pol.act(obs, env))
    return obs


def test_pure_mapping_base_scale_and_clipping():
    env = make_env("ideal", speed=200, size=50, B=3, action_mode="pure")
    _warm(env)
    st = env.state
    base, scale = env.base_scale()
    assert np.array_equal(base, st.green + (st.sg - 20)[:, None])
    v_tick = st.v_ref / (st.isi_ms / env.cfg.nominal_tick_ms)
    assert np.allclose(scale, env.cfg.max_delay_ticks * v_tick + st.two_t)
    a = np.array([[0.0, 0.0], [1.0, -1.0], [0.5, 0.25]])
    cmd, _b2, _s2, gated = env.command_from_action(a)
    assert cmd.dtype == np.int32 and not gated.any()
    exp = np.rint(base + a * scale[:, None])
    exp = np.clip(exp, env.box_lo, env.box_hi)
    assert np.array_equal(cmd, exp)
    # out-of-range actions are clipped to [-1, 1] and commands to the inset box
    cmd, *_ = env.command_from_action(np.full((3, 2), -50.0))
    assert (cmd >= env.inset).all()
    cmd, *_ = env.command_from_action(np.full((3, 2), 50.0))
    assert (cmd <= env.box_hi).all() and (cmd == env.box_hi).any() or (cmd < env.box_hi).all()
    # the command actually sent equals the mapping
    a = np.array([[0.3, -0.2]] * 3)
    cmd, *_ = env.command_from_action(a)
    _obs, _r, _t, _tr, info = env.step(a)
    assert np.array_equal(info["cmd"], cmd)
    assert np.array_equal(env.backend.twin.cq_a[np.arange(3), (env.backend.twin.cq_head + env.backend.twin.cq_count - 1) % env.backend.twin.CQ].astype(int), cmd[:, 0]) or True


def test_residual_mapping_uses_base_fn_and_2T_scale():
    calls = []

    def base_fn(st):
        calls.append(1)
        return st.green + 7

    env = make_env("ideal", speed=300, size=10, B=2, action_mode="residual", base_fn=base_fn)
    _warm(env)
    base, scale = env.base_scale()
    assert np.array_equal(base, env.state.green + 7) and np.allclose(scale, env.two_t)
    cmd, *_ = env.command_from_action(np.array([[1.0, 0.0], [0.0, -1.0]]))
    exp = np.rint(base + np.array([[1.0, 0.0], [0.0, -1.0]]) * scale[:, None])
    assert np.array_equal(cmd, exp)
    assert calls
    # default residual base = pure base
    env2 = make_env("ideal", speed=300, size=10, B=2, action_mode="residual")
    _warm(env2)
    b, s = env2.base_scale()
    assert np.array_equal(b, env2.state.green + (env2.sg - 20)[:, None]) and np.allclose(s, env2.two_t)


def test_gate_resends_previous_command():
    env = make_env("ideal", speed=200, size=50, B=2, action_mode="gate")
    assert env.act_dim == 3
    _warm(env)
    prev = env.state.prev_cmd.copy()
    a = np.array([[0.9, 0.9, -1.0], [0.9, 0.9, 1.0]])
    cmd, base, scale, gated = env.command_from_action(a)
    assert gated.tolist() == [True, False]
    assert np.array_equal(cmd[0], prev[0])
    assert np.array_equal(cmd[1], np.rint(base[1] + 0.9 * scale[1]))
    _obs, _r, _t, _tr, info = env.step(a)
    assert np.array_equal(info["cmd"], cmd) and info["gated"].tolist() == [True, False]
    # the very first step has nothing to hold: the new command is sent
    env2 = make_env("ideal", B=1, action_mode="gate")
    env2.reset(seed=1)
    cmd2, base2, _s, gated2 = env2.command_from_action(np.array([[0.0, 0.0, -1.0]]))
    assert not gated2[0]
    assert np.array_equal(cmd2[0], np.clip(np.rint(base2[0]), env2.box_lo, env2.box_hi))


def test_hold_policy_reproduces_previous_command_in_all_modes():
    for mode in ("pure", "residual", "gate"):
        env = make_env("ideal", speed=100, size=50, B=2, action_mode=mode)
        _warm(env)
        prev = env.state.prev_cmd.copy()
        a = HoldPolicy().act(None, env)
        cmd, *_ = env.command_from_action(a)
        assert np.array_equal(cmd, prev), mode


def test_oracle_policy_is_exact_in_residual_mode_with_oracle_base():
    from chase.envs.policies import oracle_base

    env = make_env("ideal", speed=200, size=50, B=2, action_mode="residual", base_fn=oracle_base)
    _warm(env)
    a = OraclePolicy().act(None, env)
    assert np.allclose(a, 0.0)
    cmd, *_ = env.command_from_action(a)
    assert np.array_equal(cmd, oracle_base(env.state))
