"""Blend-gate SAC on jpf (chase/rl/blend.py, configs/sac_blend_jpf.yaml): a zero-initialised actor sends exactly
jpf's commands, g = 0 sends the internal lead's, the mapping's gate / rounding / clipping, the wave's configs load
(every profile of the broad mixture exists), the sent command reaches the delay estimator, and a 1k-step training
smoke run without NaNs (tiny nets)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from chase.rl.blend import blend_command, gate_from_action, lead_commands
from chase.rl.residual import ChaseTrainConfig, ChaseTrainer, EnvSpec, ResidualConfig, build_env
from chase.rl.sac import SAC, SACConfig
from chase.sim.timing import load_profiles

REPO = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(REPO / "configs" / "sac_blend_jpf.yaml"))
B = 2
CELL = [[100, 10]]  # short paths (~300 slots): several jpf windows within a few hundred steps


def _spec(**kw) -> EnvSpec:
    e = copy.deepcopy(CFG["env"])
    e.update({"n_envs": B, "profile_mix": None, "cells": CELL, "cell_weights": None})
    e.update(kw)
    return EnvSpec.from_dict(e)


# ================================================================================================ mapping
def test_gate_mapping() -> None:
    a = np.array([-1.0, -0.75, -0.25, 0.0, 0.3, 1.0, -3.0, 2.0])
    assert np.allclose(gate_from_action(a), [0.0, 0.25, 0.75, 1.0, 1.0, 1.0, 0.0, 1.0])


def test_blend_command_rounding_and_clip() -> None:
    lo, hi = np.array([28, 28]), np.array([372, 272])
    c_lead = np.array([[100.0, 100.0], [100.0, 100.0], [100.0, 100.0], [30.0, 270.0], [100.0, 100.0]])
    c_jpf = np.array([[110.0, 90.0], [110.0, 90.0], [110.0, 90.0], [30.0, 270.0], [101.0, 100.0]])
    act = np.array([
        [0.0, 0.0, 0.0],      # g = 1: jpf
        [0.0, 0.0, -1.0],     # g = 0: lead
        [0.0, 0.0, -0.5],     # g = 0.5: midpoint
        [-1.0, 1.0, 0.0],     # residual pushes out of the box: clipped
        [0.0, 0.0, -0.5],     # 100.5 -> rint (half to even, as the residual path) = 100
    ])
    two_t = np.array([4.0, 4.0, 4.0, 20.0, 4.0])
    cmd, base, g = blend_command(c_lead, c_jpf, act, two_t, 0.5, lo, hi)
    assert cmd.dtype == np.int32
    assert np.allclose(g, [1.0, 0.0, 0.5, 1.0, 0.5])
    assert cmd[0].tolist() == [110, 90] and cmd[1].tolist() == [100, 100] and cmd[2].tolist() == [105, 95]
    assert cmd[3].tolist() == [28, 272]                   # 30 - 10 -> 28 (lo), 270 + 10 -> 272 (hi)
    assert base[4].tolist() == [100.5, 100.0] and cmd[4].tolist() == [100, 100]
    # the residual scale is scale_mult * 2T, and actions beyond [-1, 1] are clipped
    cmd2, _, _ = blend_command(c_lead[:1], c_lead[:1], np.array([[5.0, -0.5, 0.0]]), np.array([8.0]), 0.5, lo, hi)
    assert cmd2[0].tolist() == [104, 98]


# ================================================================================================ env
def test_zero_init_blend_equals_jpf_commands() -> None:
    """Deterministic zero-init actor on the blend env == jpf (residual env, a = 0) command for command (>= 300 steps,
    through jpf windows where lead and jpf disagree), and the delay estimators log the command actually sent."""
    eb = build_env(_spec(), B, "nominal")
    er = build_env(_spec(action_mode="residual", features={**CFG["env"]["features"], "lead_delta": False}), B,
                   "nominal")
    assert eb.act_dim == 3 and er.act_dim == 2 and eb.obs_dim == er.obs_dim + 2
    agent = SAC(eb.obs_dim, 3, SACConfig.from_dict({**CFG["sac"], "hidden": [32, 32]}))
    ob, _ = eb.reset(seed=5)
    er.reset(seed=5)
    n_win = n_diff = 0
    for k in range(600):
        a = agent.act(ob, deterministic=True)
        assert np.all(a == 0.0)
        ob, _r, _te, _tr, ib = eb.step(a)
        _o, _r, _te, _tr, ir = er.step(np.zeros((B, 2), np.float32))
        assert np.array_equal(ib["cmd"], ir["cmd"]), k
        assert np.allclose(ib["blend_g"], 1.0)
        n_win += int(ib["blend_in_window"].sum())
        n_diff += int((np.abs(ib["blend_lead"] - ib["blend_jpf"]).max(axis=1) > 0).sum())
        for b, c in enumerate(eb.bank.controllers):
            # sync: the sent command is the log entry of this step's command() — the newest one, unless the next
            # observation already asked the controller for the next command (command_first; not when held)
            j = -2 if eb.send_ok[b] else -1
            if not ib["withheld"][b] and len(c.delay.log) >= 2:
                assert (c.delay.log[j].x, c.delay.log[j].y) == tuple(ib["cmd"][b].tolist()), (k, b)
    assert n_win > 20 and n_diff > 20  # the comparison covered jpf windows where the gate matters
    assert np.isfinite(ob).all()


def test_gate_zero_sends_lead_command() -> None:
    """g = 0 and a zero residual: every sent command is the internal lead's (box-clipped) command; lead != jpf inside
    windows; and the stream stays (almost) identical to a plain lead-base env from the same seed (only jpf's dither of
    its own in-window commands can make the delay logs, hence a dithered command, differ)."""
    eb = build_env(_spec(), B, "nominal")
    el = build_env(_spec(action_mode="residual", base="lead", features={**CFG["env"]["features"], "lead_delta": False}),
                   B, "nominal")
    eb.reset(seed=5)
    el.reset(seed=5)
    a = np.zeros((B, 3), np.float32)
    a[:, 2] = -1.0
    n_diff = n_match = n = 0
    for k in range(600):
        _o, _r, _te, _tr, ib = eb.step(a)
        _o, _r, _te, _tr, il = el.step(np.zeros((B, 2), np.float32))
        assert np.allclose(ib["blend_g"], 0.0)
        s = ~ib["withheld"]
        lead = np.clip(np.rint(ib["blend_lead"]), eb.box_lo, eb.box_hi)
        assert np.array_equal(ib["cmd"][s], lead[s].astype(np.int32)), k
        n_diff += int((np.abs(ib["blend_lead"] - ib["blend_jpf"]).max(axis=1) > 0).sum())
        n_match += int((ib["cmd"] == il["cmd"]).all(axis=1).sum())
        for b, c in enumerate(eb.bank.controllers):  # sync: jpf's delay log holds lead's (sent) command, not jpf's
            j = -2 if eb.send_ok[b] else -1
            if s[b] and len(c.delay.log) >= 2:
                assert (c.delay.log[j].x, c.delay.log[j].y) == tuple(ib["cmd"][b].tolist()), (k, b)
        n += B
    assert n_diff > 20
    assert n_match / n > 0.95


def test_lead_commands_fallback_and_hold() -> None:
    class C:
        def __init__(self, lc):
            self.lead_cmd = lc

    class Bank:
        controllers = [C((5, 6)), C(None), C((7, 8))]
        hold = np.array([False, False, True])

    out = lead_commands(Bank(), np.array([[1.0, 2.0], [3.0, 4.0], [9.0, 9.0]]))
    assert out.tolist() == [[5.0, 6.0], [3.0, 4.0], [9.0, 9.0]]


def test_lead_delta_feature_and_info() -> None:
    eb = build_env(_spec(), B, "nominal")
    names = eb.features.base.feature_names()
    assert names[-2:] == ["lead_delta_x", "lead_delta_y"]
    eb.reset(seed=7)
    seen = False
    for _ in range(600):
        _o, _r, _te, _tr, ib = eb.step(np.zeros((B, 3), np.float32))
        x = eb.features.base(eb.state)[:, -2:]
        assert np.all(np.abs(x) <= CFG["env"]["features"]["flag_blue_clip"])
        seen |= bool((np.abs(x) > 0).any())
        for k in ("blend_g", "blend_in_window", "blend_lead", "blend_jpf"):
            assert ib[k].shape[0] == B
    assert seen


# ================================================================================================ configs
@pytest.mark.parametrize("name,mode,act", [("sac_residual_jpf_dr", "residual", 2), ("sac_blend_jpf", "blend", 3),
                                           ("sac_pure_dr", "pure", 2)])
def test_configs_load(name: str, mode: str, act: int) -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    import train_sac

    cfg = train_sac.resolve_config(train_sac.parse_args(["--config", f"configs/{name}.yaml"]))
    spec = EnvSpec.from_dict(cfg["env"])
    assert spec.action_mode == mode
    assert spec.command_clock_ms == 5.5 and spec.env_kw.get("inflight_guard") is True
    assert spec.cells == [[200, 50], [100, 10], [300, 25]] and spec.cell_weights == [0.4, 0.3, 0.3]
    assert spec.n_envs == 16 and spec.reward_mode == "aligned"
    assert cfg["train"]["n_step"] == 3 and cfg["train"]["wall_budget_s"] == 8400
    assert cfg["train"]["eval_every"] == 100000
    assert spec.profile_mix_start_frac == pytest.approx(0.10)
    mix = spec.profile_mix
    assert mix == {"nominal": 0.25, "realistic": 0.2, "s_relaxed": 0.15, "s_heavy": 0.1, "f_rxslow": 0.1,
                   "f_jitter": 0.05, "f_loss": 0.05, "f_spikes": 0.05, "harsh": 0.05}
    assert set(mix) <= set(load_profiles(REPO / "configs" / "sim_profiles.yaml"))
    if mode != "pure":
        assert spec.base == "jpf" and spec.shaping_in_window is False and spec.features["jpf_diag"] is True
        assert spec.features["flag_blue"] == 8
    env = build_env(spec, 16, "nominal")                       # eval-style env: mixes from step 0
    assert env.act_dim == act
    env.reset(seed=100000)
    prof = env.randomiser.counts()["profiles"]
    assert len(prof) >= 7 and sum(prof.values()) == 16
    env.step(np.zeros((16, act), np.float32))


# ================================================================================================ training
def test_blend_training_smoke_1k_steps_no_nans(tmp_path) -> None:
    cfg = copy.deepcopy(CFG)
    Bt = 4
    spec = EnvSpec.from_dict({**cfg["env"], "n_envs": Bt, "reset_every_steps": 600})
    sc = SACConfig.from_dict({**cfg["sac"], "hidden": [32, 32]})
    tc = ChaseTrainConfig.from_dict({**cfg["train"], "n_envs": Bt, "total_steps": 1000, "warmup_steps": 300,
                                     "batch_size": 64, "buffer_size": 10000, "eval_every": 800, "eval_envs": 2,
                                     "eval_paths": 2, "eval_max_steps": 1500, "checkpoint_every": 10**9,
                                     "log_every": 200, "tensorboard": False, "log_dir": str(tmp_path),
                                     "threads": 1})
    tr = ChaseTrainer(spec, sc, tc, ResidualConfig.from_dict(cfg["residual"]))
    assert tr.act_dim == 3 and tr.residual
    res = tr.train()
    tr.close()
    assert res["steps"] >= 1000 and tr.agent.n_updates > 0
    buf = tr.buffer.buffer
    n = len(buf)
    assert n > 200 and buf.act.shape[1] == 3
    for k in ("obs", "next_obs", "rew", "disc", "act"):
        assert np.isfinite(getattr(buf, k)[:n]).all(), k
    for p in tr.agent.actor.parameters():
        assert torch.isfinite(p).all()
    rows = tr.train_log.rows
    assert rows and all("train_g_mean" in r and 0.0 <= r["train_g_mean"] <= 1.0 for r in rows)
    ev = res["eval_history"]
    assert ev and all(np.isfinite(e["eval_mean"]) and 0.0 <= e["eval_g_mean"] <= 1.0 for e in ev)
