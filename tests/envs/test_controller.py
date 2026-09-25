"""Controller action mode: observe/command order and timestamps, residual base from controllers, diagnostics
features, EchoController == echo policy."""
from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from chase.classical.base import Controller, ControllerConfig, EchoController
from chase.envs.controllers import ControllerBank, diagnostics_features, residual_base_from_controllers
from chase.sim.core import MS
from tests.envs.conftest import make_env
from tests.envs.test_clock import RecordingController


def test_echo_controller_satisfies_the_protocol():
    c = EchoController()
    assert isinstance(c, Controller) and c.name == "echo"
    c.reset(ControllerConfig(speed=200, size=10))
    assert c.cfg.sg == 6
    c.observe(1000, 300, 400, 5, 5, False, True)
    assert c.command(1300) == (300 - 14, 400 - 14)
    assert c.diagnostics()["n_packets"] == 1


@pytest.mark.parametrize("clock", [None, 5.5])
def test_controller_mode_calls_observe_then_command_with_the_right_timestamps(clock):
    B = 3
    ctrls = [RecordingController() for _ in range(B)]
    # guard off: this checks the one-command-per-step timing contract (the guard's skips: tests/envs/test_guard.py)
    env = make_env("ideal", speed=100, size=50, B=B, action_mode="controller", controllers=ctrls,
                   command_clock_ms=clock, inflight_guard=False)
    obs, info = env.reset(seed=4)
    assert env.act_dim == 2 and obs.shape == (B, env.obs_dim)
    for b, (c, sp, sz) in enumerate(zip(ctrls, env.speed, env.size)):
        assert c.calls[0] == ("reset", int(sp), float(sz)) and c.cfg.obs_mode == "abs_diff"
        assert [k[0] for k in c.calls[1:]] == ["observe"]  # the first packet only, no command yet
        assert c.calls[1][1] == info["t_now"][b]  # t_0 = its arrival, in both modes
    n = 40
    t_sends = []
    for _ in range(n):
        t_sends.append(env.t_send_next.copy())
        obs, _r, _t, _tr, info = env.step(None)  # the action is ignored in controller mode
        assert np.array_equal(info["t_send"], t_sends[-1])
        for b, c in enumerate(ctrls):  # the command sent = the controller's output at that instant, clipped
            assert c.calls[-1][0] in ("command", "observe")
            k_cmd = max(i for i, k in enumerate(c.calls) if k[0] == "command")
            last_obs = [k for k in c.calls[:k_cmd] if k[0] == "observe"][-1]
            exp = np.clip(np.array([last_obs[2] + 100, last_obs[3] + 50]), env.box_lo, env.box_hi)
            assert np.array_equal(info["cmd"][b], exp)
    assert env.bank.n_command == n * B
    for b, c in enumerate(ctrls):
        cmds = [k for k in c.calls if k[0] == "command"]
        obsv = [k for k in c.calls if k[0] == "observe"]
        assert len(cmds) == n  # exactly one command() per step
        assert [k[1] for k in cmds] == [int(t[b]) for t in t_sends]  # at the send instant
        assert all(o[4] >= 0 and o[5] >= 0 for o in obsv)  # abs_diff semantics
        if clock is None:
            # packet mode: observe(arrival), command(arrival + 0.3 ms client compute), alternating
            assert [k[0] for k in c.calls[1:]] == ["observe", "command"] * n + ["observe"]
            assert all(o[1] + 300 == cm[1] for o, cm in zip(obsv, cmds))
        else:
            # clock mode: a packet is observed in the first slot at or after its arrival, before that slot's
            # command (slot = command instant - 0.3 ms); arrivals strictly increase
            slot_prev = -1
            pending_obs: list[int] = []
            for k in c.calls[1:]:
                if k[0] == "command":
                    slot = k[1] - 300
                    assert all(slot_prev < t <= slot for t in pending_obs)
                    pending_obs, slot_prev = [], slot
                else:
                    pending_obs.append(k[1])
            assert all(t > slot_prev for t in pending_obs)  # ingested after the last command: later packets
            ts = [o[1] for o in obsv]
            assert all(a < b_ for a, b_ in pairwise(ts))


def test_controller_command_reaches_the_app():
    B = 2
    ctrls = [RecordingController() for _ in range(B)]
    env = make_env("ideal", speed=100, size=50, B=B, action_mode="controller", controllers=ctrls)
    env.reset(seed=1)
    cmds = []
    for _ in range(30):
        _o, _r, _t, _tr, info = env.step(None)
        cmds.append(info["cmd"].copy())
    # the blue the twin shows is the last applied command: the one of this step or (still in flight / waiting
    # for the RX floor) the previous step's
    tw = env.backend.twin
    for b in range(B):
        assert np.array_equal(tw.blue_pos[b], cmds[-1][b]) or np.array_equal(tw.blue_pos[b], cmds[-2][b])
        assert not np.array_equal(cmds[-1][b], cmds[0][b])  # the green moved: the controller's output follows it


def test_residual_base_from_controllers_feeds_observe_and_memoises_command():
    B = 3
    ctrls = [RecordingController() for _ in range(B)]
    base_fn = residual_base_from_controllers(ctrls)
    env = make_env("ideal", speed=200, size=50, B=B, action_mode="residual", base_fn=base_fn)
    assert env.bank is base_fn.bank  # adopted: the env drives observe()
    env.reset(seed=2)
    for _ in range(25):
        base, scale = env.base_scale()  # a policy may query the base ...
        base2, _ = env.base_scale()     # ... more than once per step: one command() per send instant
        assert np.array_equal(base, base2) and np.allclose(scale, env.two_t)
        _obs, _r, _t, _tr, info = env.step(np.zeros((B, 2)))
        assert np.array_equal(info["base"], base)
    for c in ctrls:
        cmds = [k for k in c.calls if k[0] == "command"]
        assert len(cmds) == 25 and len({k[1] for k in cmds}) == 25
        assert sum(k[0] == "observe" for k in c.calls) == 26
    # a = 0 -> the command is the controller's own (clipped); a = +1 -> +2T
    base, _ = env.base_scale()
    cmd0, *_ = env.command_from_action(np.zeros((B, 2)))
    cmd1, *_ = env.command_from_action(np.ones((B, 2)))
    assert np.array_equal(cmd0, np.clip(np.rint(base), env.box_lo, env.box_hi))
    assert np.array_equal(cmd1, np.clip(np.rint(base + env.two_t[:, None]), env.box_lo, env.box_hi))


def test_diagnostics_features_appended_in_key_order_missing_is_zero():
    B = 2
    ctrls = [RecordingController() for _ in range(B)]
    keys = ["n_obs", "missing_key", "last_t"]
    env = make_env("ideal", B=B, action_mode="controller", controllers=ctrls, diag_keys=keys)
    assert env.obs_dim == 56 + 3 and env.feature_names()[-3:] == ["diag_n_obs", "diag_missing_key", "diag_last_t"]
    obs, _ = env.reset(seed=1)
    for _ in range(10):
        obs, *_ = env.step(None)
    d = diagnostics_features(ctrls, keys)
    for b, c in enumerate(ctrls):
        dg = c.diagnostics()
        assert d[b].tolist() == [dg["n_obs"], 0.0, dg["last_t"]]
    # the obs carries the same block (clipped to the obs range: last_t is large)
    assert np.array_equal(obs[:, -3], np.clip(d[:, 0], -100, 100).astype(np.float32))
    assert (obs[:, -2] == 0).all()
    assert (obs[:, -1] == 100).all()  # clipped
    # composes with a user extra_features block, user block first
    env2 = make_env("ideal", B=B, action_mode="controller", controllers=[RecordingController() for _ in range(B)],
                    diag_keys=["n_obs"], extra_features=lambda st: np.full((st.green.shape[0], 2), 0.25),
                    extra_dim=2)
    obs2, _ = env2.reset(seed=1)
    assert env2.obs_dim == 56 + 3 and (obs2[:, -3:-1] == 0.25).all() and (obs2[:, -1] == 1).all()


def test_controller_mode_needs_controllers_and_factory_works():
    with pytest.raises(ValueError):
        make_env("ideal", B=2, action_mode="controller")
    env = make_env("ideal", B=2, action_mode="controller", controllers=EchoController)
    assert env.bank.names == ["echo", "echo"]
    with pytest.raises(ValueError):
        ControllerBank([EchoController()], 2)


def test_echo_controller_matches_the_echo_policy_in_pure_mode():
    B = 2
    e_env = make_env("ideal", speed=100, size=10, B=B, action_mode="pure")
    c_env = make_env("ideal", speed=100, size=10, B=B, action_mode="controller", controllers=EchoController)
    o1, _ = e_env.reset(seed=8)
    o2, _ = c_env.reset(seed=8)
    for _ in range(80):
        o1, _r, _t, _tr, i1 = e_env.step(np.zeros((B, 2)))
        o2, _r, _t, _tr, i2 = c_env.step(None)
        assert np.array_equal(i1["cmd"], i2["cmd"])
    assert np.array_equal(o1, o2)
    assert c_env.bank.mean_diagnostics()["n_packets"] == 81
    assert MS == 1000
