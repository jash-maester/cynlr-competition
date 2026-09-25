"""RS-1 residual SAC: zero-init == base (identical commands), extra features, a short aligned training loop
with updates and no NaNs, and the run registry."""
from __future__ import annotations

import csv

import numpy as np
import pytest
import torch

from chase.rl.features import ExtraFeatures, FeatureConfig
from chase.rl.residual import (
    REGISTRY_FIELDS,
    ChaseTrainConfig,
    ChaseTrainer,
    EnvSpec,
    ResidualConfig,
    append_registry,
    build_env,
    config_hash,
    critic_update,
)
from chase.rl.sac import SAC, SACConfig

B = 4


def _spec(**kw) -> EnvSpec:
    base = {"profile": "ideal", "speed": 200, "size": 50, "command_clock_ms": 5.5, "action_mode": "residual",
            "base": "lead", "base_tuned": True, "reward_mode": "aligned", "n_envs": B}
    base.update(kw)
    return EnvSpec.from_dict(base)


def _sac(zero_init: bool = True) -> SACConfig:
    return SACConfig(hidden=(32, 32), actor_last_layer_zero_init=zero_init, target_entropy=-4.0, init_alpha=0.05)


def _run_cmds(env, act_fn, n_steps: int, seed: int) -> np.ndarray:
    obs, _ = env.reset(seed=seed)
    cmds = []
    for _ in range(n_steps):
        a = act_fn(obs)
        obs, _r, _te, _tr, info = env.step(a)
        cmds.append(info["cmd"].copy())
    return np.stack(cmds)


def test_zero_init_residual_reproduces_the_base_commands_for_200_steps() -> None:
    spec = _spec()
    env_base = build_env(spec)
    env_pol = build_env(spec)
    assert env_base.obs_dim == 56 + env_base.features.dim and env_base.features.dim == 2 * 16 + 4 + 10 + 2
    torch.manual_seed(0)
    agent = SAC(env_pol.obs_dim, env_pol.act_dim, _sac(zero_init=True))
    base_cmds = _run_cmds(env_base, lambda o: np.zeros((B, 2), np.float32), 200, seed=3)
    pol_cmds = _run_cmds(env_pol, lambda o: agent.act(o, deterministic=True), 200, seed=3)
    assert pol_cmds.shape == (200, B, 2)
    assert np.array_equal(base_cmds, pol_cmds)
    # sanity: the base is not degenerate (commands move) and a non-zero action changes the commands
    assert len({tuple(c) for c in base_cmds[:, 0]}) > 20
    other = _run_cmds(build_env(spec), lambda o: np.full((B, 2), 0.5, np.float32), 200, seed=3)
    assert not np.array_equal(base_cmds, other)


def test_extra_features_track_packets_and_are_finite() -> None:
    spec = _spec()
    env = build_env(spec)
    feat: ExtraFeatures = env.features
    obs, _ = env.reset(seed=1)
    assert np.isfinite(obs).all() and obs.shape == (B, env.obs_dim)
    n_before = feat.n_packets.copy()
    for _ in range(60):
        obs, *_ = env.step(np.zeros((B, 2), np.float32))
    assert (feat.n_packets > n_before).all()  # the on_packet hook sees every packet
    names = feat.feature_names()
    assert names[0] == "ex_h0" and "diag_d_hat_ms" in names and names[-1] == "base_lead_y"
    x = feat(env.state)
    assert x.shape == (B, feat.dim) and np.isfinite(x).all()
    hist = x[:, : 2 * feat.H]
    assert set(np.unique(hist)).issubset({0.0, 1.0})
    ages = x[:, 2 * feat.H : 2 * feat.H + 2]
    assert (ages >= 0).all() and (ages <= feat.cfg.age_clip).all()
    # reset clears the history
    env.reset(seed=2)
    assert feat.n_packets.max() == 1 and feat.ex_hist[:, 1:].sum() == 0
    # a pure-mode env has no bank: base features are zero, flag history still works
    pure = build_env(_spec(action_mode="pure", features={"base_diag": [], "base_lead": False}))
    pure.reset(seed=1)
    assert pure.features.dim == 2 * 16 + 4 and pure.act_dim == 2


def test_critic_update_leaves_actor_untouched() -> None:
    torch.manual_seed(0)
    agent = SAC(6, 2, _sac())
    before = [p.detach().clone() for p in agent.actor.parameters()]
    g = torch.Generator().manual_seed(0)
    batch = {"obs": torch.randn(32, 6, generator=g), "act": torch.rand(32, 2, generator=g) * 2 - 1,
             "rew": torch.randn(32, generator=g), "next_obs": torch.randn(32, 6, generator=g),
             "done": torch.zeros(32), "disc": torch.full((32,), 0.9)}
    stats = critic_update(agent, batch)
    assert all(np.isfinite(v) for v in stats.values()) and agent.n_updates == 1
    for p, b in zip(agent.actor.parameters(), before):
        assert torch.equal(p, b)


@pytest.mark.parametrize("reward_mode", ["aligned", "proxy"])
def test_training_loop_runs_updates_without_nans_and_writes_logs(tmp_path, reward_mode) -> None:
    spec = _spec(reward_mode=reward_mode)
    tc = ChaseTrainConfig(total_steps=2000, n_envs=B, warmup_steps=400, warm_mode="base", utd=0.5, batch_size=64,
                          buffer_size=10_000, gamma=0.9, eval_every=1000, eval_envs=2, eval_paths=2,
                          final_eval_paths=2, eval_max_steps=1500, checkpoint_every=1000, log_every=200,
                          log_dir=str(tmp_path / "run"), seed=0, threads=1)
    rc = ResidualConfig(l2_penalty=0.01, warm_noise=0.1, init_std=0.1)
    rows: list[dict] = []
    trainer = ChaseTrainer(spec, _sac(), tc, rc, progress_fn=rows.append)
    base = trainer.evaluate_base()
    assert base["base_paths"] == 2 and np.isfinite(base["base_mean"])
    res = trainer.train()
    trainer.close()
    assert res["steps"] >= 2000 and res["stopped"] is None
    assert trainer.n_warm_updates > 0 and trainer.agent.n_updates > trainer.n_warm_updates  # critic-only, then full
    train_rows = [r for r in rows if "sps" in r]
    assert train_rows and "actor_loss" in train_rows[-1] and "critic_loss" in train_rows[-1]
    for r in train_rows:  # SAC statistics must stay finite (train_err_mean is NaN until the first path completes)
        for k, v in r.items():
            if k != "train_err_mean" and isinstance(v, float):
                assert np.isfinite(v), (k, v)
    evals = [r for r in rows if "eval_mean" in r]
    assert len(evals) == 2 and all(np.isfinite(r["eval_mean"]) for r in evals)
    assert (tmp_path / "run" / "train.csv").exists() and (tmp_path / "run" / "eval.csv").exists()
    assert (tmp_path / "run" / "latest.pt").exists() and (tmp_path / "run" / "best.pt").exists()
    with open(tmp_path / "run" / "eval.csv") as f:
        header = f.readline().strip().split(",")
    assert {"step", "eval_mean", "eval_p95", "eval_pass"} <= set(header)
    # the deterministic policy still produces finite actions and the buffer got the (penalised) transitions
    a = trainer.policy_act(np.zeros((B, trainer.obs_dim), np.float32), True)
    assert np.isfinite(a).all() and len(trainer.buffer) > 0


def test_registry_row_written_and_appended(tmp_path) -> None:
    p = tmp_path / "registry.csv"
    cfg = {"env": {"speed": 200}, "sac": {"lr": 1e-3}, "run": {"run_id": "x"}}
    h = config_hash(cfg)
    assert h == config_hash({**cfg, "run": {"run_id": "y"}}) and len(h) == 10
    row = {"run_id": "r1", "config_hash": h, "git_commit": "abc", "seed": 0, "profile": "nominal", "cell": "200,50",
           "steps": 10, "eval_mean": 1.234567, "eval_p95": float("nan"), "eval_pass": 0.5, "status": "finished"}
    append_registry(p, row)
    append_registry(p, {**row, "run_id": "r2"})
    with open(p) as f:
        rows = list(csv.DictReader(f))
    assert [r["run_id"] for r in rows] == ["r1", "r2"] and list(rows[0].keys()) == list(REGISTRY_FIELDS)
    assert rows[0]["eval_mean"] == "1.2346" and rows[0]["eval_p95"] == "nan" and rows[0]["base_mean"] == ""


def test_curriculum_and_feature_config_parsing() -> None:
    spec = _spec(curriculum=[{"profile": "ideal", "until": 100}, {"profile": "nominal"}])
    assert spec.profile_at(0) == "ideal" and spec.profile_at(99) == "ideal" and spec.profile_at(100) == "nominal"
    fc = FeatureConfig.from_dict({"flag_history": 8, "base_diag": None})
    assert fc.flag_history == 8 and fc.base_diag == [] and ExtraFeatures(2, fc).dim == 16 + 4 + 2


@pytest.mark.parametrize("sync", [True, False])
def test_sync_base_keeps_the_delay_estimator_matching_under_a_residual_offset(sync) -> None:
    """A constant residual offset must not break the base's echo matching (n_unmatched) when synced."""
    env = build_env(_spec(profile="nominal", sync_base=sync))
    env.reset(seed=5)
    for _ in range(300):
        env.step(np.full((B, 2), -0.1, np.float32))
    d = env.bank.mean_diagnostics()
    ctrl = env.bank.controllers[0]
    if sync:
        assert d["n_unmatched"] < 0.1 * d["n_packets"] and d["n_delay_samples"] > 100
        # the sent command is in the log (log[-1] is the *next* slot's command, queried by the base-lead feature)
        assert int(env.last_cmd[0, 0]) in [c.x for c in list(ctrl.delay.log)[-2:]]
    else:
        assert d["n_unmatched"] > 0.8 * d["n_packets"]
