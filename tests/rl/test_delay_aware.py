"""DA-1 / DA-2 delay-aware SAC: the delay feature block (obs dim, finite values, own estimator in pure mode),
n-step returns through the trainer's collector / buffer path (hand-checked), the forecast labeller against the
twin's ground truth, the aux head on synthetic data (loss decreases) and a 2k-step training loop with the aux head
and n-step proxy rewards on (finite losses, checkpoint carries the head)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from chase.rl.aux_head import AuxBuffer, AuxConfig, AuxTrainer, ForecastLabeler
from chase.rl.delay_aware import (
    CombinedFeatures,
    DelayFeatureConfig,
    DelayFeatures,
    build_features,
    nstep_targets,
)
from chase.rl.features import ExtraFeatures
from chase.rl.residual import ChaseTrainConfig, ChaseTrainer, EnvSpec, ResidualConfig, build_env
from chase.rl.sac import SAC, SACConfig

B = 4
BASE_OBS = 56
RES_EXTRAS = 2 * 16 + 4 + 10 + 2   # sac_residual.yaml features (48)
HORIZONS = [1, 2, 4, 8]


def _spec(**kw) -> EnvSpec:
    base = {"profile": "ideal", "speed": 200, "size": 50, "command_clock_ms": 5.5, "action_mode": "residual",
            "base": "lead", "base_tuned": True, "reward_mode": "aligned", "n_envs": B}
    base.update(kw)
    return EnvSpec.from_dict(base)


def _sac() -> SACConfig:
    return SACConfig(hidden=(32, 32), actor_last_layer_zero_init=True, target_entropy=-4.0, init_alpha=0.05)


def _roll(env, n: int, seed: int):
    obs, _ = env.reset(seed=seed)
    for _ in range(n):
        obs, *_ = env.step(np.zeros((B, 2), np.float32))
    return obs


# ================================================================================================ layer 1
def test_delay_features_change_the_obs_dim_and_stay_finite() -> None:
    off = build_env(_spec())
    assert off.obs_dim == BASE_OBS + RES_EXTRAS and isinstance(off.features, ExtraFeatures)  # default: unchanged
    env = build_env(_spec(delay_features={"enabled": True}))
    assert isinstance(env.features, CombinedFeatures) and env.features.dim == RES_EXTRAS + 6
    assert env.obs_dim == BASE_OBS + RES_EXTRAS + 6
    names = env.features.feature_names()
    assert names[-6:] == list(DelayFeatures.NAMES) and names[0] == "ex_h0"
    obs = _roll(env, 300, seed=3)
    assert obs.shape == (B, env.obs_dim) and np.isfinite(obs).all()
    x = env.features.delay(env.state)
    assert x.shape == (B, 6) and np.isfinite(x).all()
    d_hat, d_sig, cons, infl, snap_age, apply_off = x.T
    assert (d_hat >= 0).all() and (d_hat < 5).all() and (d_sig >= 0).all()        # ideal: sub-tick delay
    assert set(np.unique(cons)) <= {0.0, 1.0} and (infl >= 0).all()
    assert (snap_age > 5).all() and (snap_age < 20).all()                         # ~R + tick/2 + slot age
    assert np.allclose(apply_off, snap_age + d_hat, atol=1e-6)                    # (snapshot age + d_hat) / T
    # the base ExtraFeatures attributes still reach through the wrapper (train_sac.py / the residual tests use them)
    assert env.features.n_packets.min() > 0 and env.features.H == 16
    # the delay features are the base's own estimate (residual mode reads the bank)
    d = env.bank.controllers[0].diagnostics()
    assert np.isclose(x[0, 0], min(d["d_hat_ms"] / 5.5, 50.0))
    # cmd_ages adds M = 6 command ages in ticks
    env2 = build_env(_spec(delay_features={"enabled": True, "cmd_ages": True}))
    assert env2.features.dim == RES_EXTRAS + 12 and env2.features.feature_names()[-1] == "da_cmd5_age_ticks"
    _roll(env2, 20, seed=1)
    ages = env2.features.delay(env2.state)[:, 6:]
    assert (np.diff(ages, axis=1) > 0).all() and (ages[:, 0] >= 0).all()          # newest first, in ticks
    # config parsing: None / False -> off, True -> defaults
    assert not DelayFeatureConfig.from_dict(None).enabled and DelayFeatureConfig.from_dict(True).enabled
    assert build_features(2, None, False).dim == RES_EXTRAS


def test_delay_features_run_their_own_estimator_without_a_base() -> None:
    env = build_env(_spec(action_mode="pure", features={"base_diag": [], "base_lead": False},
                          delay_features={"enabled": True}))
    assert env.bank is None and env.features.delay.own is not None and len(env.features.delay.own) == B
    obs = _roll(env, 300, seed=1)
    assert np.isfinite(obs).all()
    est = env.features.delay.own
    assert all(e.n_samples > 5 and e.n_unmatched == 0 and e.n_dithered == 0 for e in est)  # echo matched, no dither
    x = env.features.delay(env.state)
    assert (x[:, 0] > 0).all() and (x[:, 0] < 2).all()                             # a real sub-tick d-hat, not the prior
    env.reset(seed=2)
    assert all(e.n_samples == 0 for e in est)                                      # reset hook clears the estimators


# ================================================================================================ layer 2
def test_nstep_returns_through_the_trainer_collector_and_buffer(tmp_path) -> None:
    n, gamma, l2 = 3, 0.5, 0.01
    tc = ChaseTrainConfig(total_steps=100, n_envs=B, warmup_steps=100, utd=0.5, batch_size=64, buffer_size=10_000,
                          gamma=gamma, n_step=n, eval_every=10**9, eval_envs=2, eval_paths=1, log_dir=str(tmp_path),
                          seed=0, threads=1)
    trainer = ChaseTrainer(_spec(reward_mode="proxy"), _sac(), tc, ResidualConfig(l2_penalty=l2))
    assert trainer.buffer.n_step == n and trainer.buffer.gamma == gamma
    env = trainer.env
    obs, _ = env.reset(seed=0)
    rng = np.random.default_rng(0)
    rewards, acts = [], []
    T = 8
    for _ in range(T):
        a = rng.uniform(-0.3, 0.3, size=(B, 2)).astype(np.float32)
        next_obs, _r, _te, _tr, info = env.step(trainer.to_env_action(a))
        trainer.collector.on_step(obs, a, next_obs, info)
        rewards.append(np.asarray(info["proxy_reward"], np.float64))
        acts.append(a)
        obs = next_obs
    R = np.stack(rewards)                                  # (T, B) proxy rewards in step order
    pen = l2 * (np.stack(acts) ** 2).sum(-1)               # (T, B) L2 penalty applied at insertion
    buf = trainer.buffer.buffer
    assert len(buf) == (T - n + 1) * B                     # one full window per env per step once the window fills
    for b in range(B):
        ret, disc = nstep_targets(R[:, b] - pen[:, b], n, gamma)
        rows = np.arange(T - n + 1) * B + b                # windows are written env-major per step
        assert np.allclose(buf.rew[rows], ret, atol=1e-5), b
        assert np.allclose(buf.disc[rows], disc) and np.all(buf.done[rows] == 0)
        assert np.allclose(buf.act[rows], np.stack(acts)[: T - n + 1, b])
    # hand check of the helper itself
    ret, disc = nstep_targets([1.0, 2.0, 3.0, 4.0], 3, 0.5)
    assert np.allclose(ret, [1 + 1 + 0.75, 2 + 1.5 + 1.0]) and np.allclose(disc, 0.125)
    trainer.close()


# ================================================================================================ layer 3
def test_forecast_labeller_matches_the_twin_ground_truth() -> None:
    env = build_env(_spec(profile="nominal"))
    buf = AuxBuffer(5000, env.obs_dim, len(HORIZONS))
    lab = ForecastLabeler(buf, B, env.obs_dim, HORIZONS, max_wait=16, ring=64)
    obs, _ = env.reset(seed=2)
    truth: dict[tuple[int, int], tuple[np.ndarray, int]] = {}
    recs: dict[bytes, tuple] = {}
    for _ in range(80):
        tw = env.backend.twin
        for b in range(B):
            truth[(b, int(tw.n_ticks_total[b]))] = (tw.green_pos[b].astype(np.float64), int(tw.path_id[b]))
            recs[obs[b].tobytes()] = (b, int(env.snap_tick[b]), env.state.green[b].astype(np.float64),
                                      max(float(env.state.v_ref[b]), 1.0))
        lab.observe(obs, env)
        obs, *_ = env.step(np.zeros((B, 2), np.float32))
    assert lab.n_labelled > 200 and lab.n_dropped == 0 and lab.n_pending <= 2 * B  # labels arrive within ~2 steps
    n_exact = 0
    for i in range(len(buf)):
        b, snap, green, vref = recs[buf.obs[i].tobytes()]
        assert (green > 0).all()                                            # uninitialised (0, 0) snapshots masked
        for j, k in enumerate(HORIZONS):
            if buf.mask[i, j] == 1 and (b, snap + k) in truth and (b, snap) in truth:  # both ticks sampled
                pos, pid = truth[(b, snap + k)]
                assert pid == truth[(b, snap)][1]                           # no path change inside the horizon
                assert np.allclose(buf.target[i, j], (pos - green) / vref, atol=1e-5)
                n_exact += 1
    assert n_exact > 500
    t = buf.target[: len(buf)]
    m = buf.mask[: len(buf)]
    assert np.isfinite(t).all() and (np.abs(t) <= 10).all() and m.mean() > 0.8
    # displacement grows with the horizon (the green moves at a steady speed along the path)
    mag = np.linalg.norm(t, axis=-1)
    ok = m.all(axis=1)
    assert mag[ok, 3].mean() > mag[ok, 0].mean() * 3


def test_aux_head_learns_a_synthetic_forecast() -> None:
    torch.manual_seed(0)
    obs_dim, n_h = 12, len(HORIZONS)
    agent = SAC(obs_dim, 2, SACConfig(hidden=(64, 64), actor_last_layer_zero_init=True))
    aux = AuxTrainer(AuxConfig(enabled=True, horizons=HORIZONS, weight=1.0, lr=3e-3, batch_size=128), agent,
                     obs_dim, B, seed=0)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, obs_dim)).astype(np.float32)
    W = rng.normal(size=(obs_dim, 2)).astype(np.float32) * 0.5
    Y = np.stack([(k / 4.0) * (X @ W) for k in HORIZONS], axis=1).astype(np.float32)   # displacement ~ k * v
    aux.buffer.add(X, Y, np.ones((4000, n_h), np.float32))
    first = aux.update()["aux_loss"]
    losses = [aux.update()["aux_loss"] for _ in range(300)]
    assert np.isfinite(losses).all() and np.mean(losses[-20:]) < 0.2 * first
    assert aux.n_updates == 301
    # the trunk is shared with the actor: the actor's hidden layers moved, its zero-init output layer did not
    assert agent.actor.net[-1].weight.abs().sum() == 0
    # detach: the trunk is frozen w.r.t. the aux loss
    agent2 = SAC(obs_dim, 2, SACConfig(hidden=(64, 64), actor_last_layer_zero_init=True))
    before = [p.detach().clone() for p in agent2.actor.net[:-1].parameters()]
    aux2 = AuxTrainer(AuxConfig(enabled=True, horizons=HORIZONS, detach=True), agent2, obs_dim, B, seed=0)
    aux2.buffer.add(X[:512], Y[:512], np.ones((512, n_h), np.float32))
    for _ in range(5):
        aux2.update()
    assert all(torch.equal(p, q) for p, q in zip(agent2.actor.net[:-1].parameters(), before))
    # masked horizons carry no loss
    z = aux.buffer.sample(64)
    z["mask"][:, :] = 0.0
    loss, _ = aux.loss(z)
    assert loss.item() == 0.0
    # state round-trip into a trainer with the same config (optimiser groups must match: head + trunk)
    aux3 = AuxTrainer(aux.cfg, SAC(obs_dim, 2, SACConfig(hidden=(64, 64))), obs_dim, B, seed=0)
    aux3.load_state_dict(aux.state_dict())
    assert aux3.n_updates == aux.n_updates
    assert all(torch.equal(p, q) for p, q in zip(aux3.head.parameters(), aux.head.parameters()))


@pytest.mark.parametrize("n_step", [3])
def test_training_loop_with_aux_head_delay_features_and_nstep_proxy(tmp_path, n_step) -> None:
    spec = _spec(reward_mode="proxy", delay_features={"enabled": True})
    tc = ChaseTrainConfig(total_steps=2000, n_envs=B, warmup_steps=400, warm_mode="base", utd=0.5, batch_size=64,
                          buffer_size=10_000, gamma=0.9, n_step=n_step, eval_every=1000, eval_envs=2, eval_paths=2,
                          final_eval_paths=2, eval_max_steps=1500, checkpoint_every=1000, log_every=200,
                          log_dir=str(tmp_path / "run"), seed=0, threads=1)
    ac = AuxConfig(enabled=True, horizons=HORIZONS, weight=0.1, batch_size=64, buffer_size=5000)
    rows: list[dict] = []
    trainer = ChaseTrainer(spec, _sac(), tc, ResidualConfig(l2_penalty=0.005), progress_fn=rows.append, aux_cfg=ac)
    assert trainer.aux is not None and trainer.obs_dim == BASE_OBS + RES_EXTRAS + 6
    res = trainer.train()
    trainer.close()
    assert res["steps"] >= 2000 and trainer.agent.n_updates > trainer.n_warm_updates > 0
    assert trainer.aux.n_updates > 0 and trainer.aux.labeler.n_labelled > 1000
    train_rows = [r for r in rows if "sps" in r]
    assert "aux_loss" in train_rows[-1] and "aux_rmse_last" in train_rows[-1]
    for r in train_rows:
        for k, v in r.items():
            if k != "train_err_mean" and isinstance(v, float):
                assert np.isfinite(v), (k, v)
    evals = [r for r in rows if "eval_mean" in r]
    assert len(evals) == 2 and all(np.isfinite(r["eval_mean"]) for r in evals)
    ck = torch.load(tmp_path / "run" / "latest.pt", weights_only=False)
    assert "aux" in ck["extra"] and ck["extra"]["aux"]["horizons"] == HORIZONS
    assert trainer.buffer.n_step == n_step
