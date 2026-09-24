"""ChaseEnv: observation shape/finiteness, path-boundary truncation, determinism, info, learning mode."""
from __future__ import annotations

import numpy as np

from chase.envs.chase_env import ChaseEnv, load_env_config
from chase.envs.policies import RandomPolicy
from tests.envs.conftest import make_env, rollout


def test_config_defaults_load():
    cfg = load_env_config()
    assert cfg.K == 8 and cfg.M == 6 and cfg.lam == 0.1
    assert cfg.action_mode in ("pure", "residual", "gate") and cfg.reward_mode in ("aligned", "proxy")
    env = ChaseEnv(cfg, n_envs=2)
    assert env.num_envs == 2 and env.obs_dim == env.obs_builder.obs_dim == 56 and env.act_dim == 2


def test_obs_shape_dtype_finite_over_2k_steps_in_harsh():
    B = 16
    env = make_env("harsh", speed=[100, 200, 300, 500], size=[10, 50, 100], B=B, action_mode="gate")
    pol = RandomPolicy(3)
    obs, info = env.reset(seed=7)
    assert obs.shape == (B, env.obs_dim) and obs.dtype == np.float32
    assert env.act_dim == 3
    names = env.obs_builder.feature_names()
    assert len(names) == env.obs_dim
    for _ in range(2000):
        a = pol.act(obs, env)
        obs, r, term, _trunc, info = env.step(a)
        assert obs.shape == (B, env.obs_dim) and obs.dtype == np.float32
        assert np.isfinite(obs).all()
        assert r.shape == (B,) and np.isfinite(r).all()
        assert not term.any()
        assert info["step_id"].shape == (B,) and info["step_id"].dtype == np.int64
    assert (np.abs(obs) <= env.obs_builder.clip).all()
    # the pane estimate grows with what was seen, never below the floor
    est = env.obs_builder.pane_estimate()
    assert (est[:, 0] >= 800).all() and (est[:, 1] >= 600).all()
    assert (est <= np.stack([env.backend.twin.pane_w, env.backend.twin.pane_h], 1) + 1).all()
    # speeds / sizes sampled from the lists and known to the env
    assert set(np.unique(info["speed"])) <= {100, 200, 300, 500}
    assert (env.backend.twin.speed == env.speed).all() and np.allclose(env.backend.twin.size_pct, env.size)
    assert np.allclose(env.backend.twin.T * 2, env.two_t) and (env.backend.twin.sg == env.sg).all()


def test_path_boundary_sets_truncated_and_path_done():
    B = 6
    env = make_env("ideal", speed=100, size=50, B=B)
    _errs, infos, _ = rollout(env, "echo", 900, seed=2)  # ~3 paths of 298 ticks each at 6.5 ms/step
    trunc = np.stack([env_trunc for env_trunc in (i["junction"] for i in infos)])
    n_trunc = trunc.sum(axis=0)
    assert (n_trunc >= 2).all() and (n_trunc <= 4).all()
    pids = np.stack([i["path_id"] for i in infos])
    # truncated exactly where path_id increments
    assert np.array_equal(trunc[1:], pids[1:] != pids[:-1])
    done = [d for i in infos for d in i["path_done"]]
    assert len(done) == int(n_trunc.sum())
    for b, pid, err, n in done:
        assert 0 <= err <= 100 and n == 298  # strict end test: 3N-2 ticks scored per path
    # error_pct info agrees with the twin's own display value
    assert np.allclose(infos[-1]["error_pct"], env.backend.twin.error_pct())
    # the snapshot-only junction detector (jump > 4 v_ref or a > 90 deg turn) catches most boundaries; a new
    # path that leaves in roughly the old direction is invisible to it by construction (position is continuous)
    det = np.stack([i["junction_detected"] for i in infos])
    hits = [det[t: t + 15, b].any() for b in range(B) for t in np.flatnonzero(trunc[:, b])]
    assert np.mean(hits) >= 0.45, hits  # measured 62 % on this cell (NOTES_env.md)
    assert det[:20].any(axis=0).all()  # the jump from the (0,0) start snapshot to the first real green


def _trace(seed, B=5, n=400, profile="harsh"):
    env = make_env(profile, speed=[100, 300], size=[10, 100], B=B)
    pol = RandomPolicy(11)
    obs, _ = env.reset(seed=seed)
    out = [obs]
    rew = []
    for _ in range(n):
        obs, r, _t, _tr, _info = env.step(pol.act(obs, env))
        out.append(obs)
        rew.append(r)
    return np.stack(out), np.stack(rew), env.backend.twin.blue_pos.copy(), env.backend.twin.err_cnt.copy()


def test_determinism_under_seed():
    a = _trace(5)
    b = _trace(5)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    c = _trace(6)
    assert not np.array_equal(a[0], c[0])


def test_reset_without_seed_gives_fresh_but_reproducible_twins():
    def run(env, seed):
        obs, _ = env.reset(seed=seed)
        for _ in range(60):
            obs, *_ = env.step(np.zeros((2, 2)))
        return obs

    env = make_env("nominal", B=2)
    o1 = run(env, 3)
    o2 = run(env, None)
    assert env.seed == 4
    env2 = make_env("nominal", B=2)
    o3 = run(env2, 4)
    assert np.array_equal(o2, o3) and not np.array_equal(o1, o2)


def test_info_ground_truth_fields():
    env = make_env("nominal", speed=200, size=50, B=4)
    _e, infos, _ = rollout(env, "echo", 300, seed=9)
    info = infos[-1]
    for k in ("error_pct", "path_id", "junction", "d_true_ticks", "n", "speed", "size", "ticks_elapsed",
              "step_id", "aligned", "base", "scale", "cmd"):
        assert k in info
    assert (info["n"] == 200).all() and (info["speed"] == 200).all() and (info["size"] == 50).all()
    d = np.concatenate([i["d_true_ticks"] for i in infos[50:]])
    assert np.isfinite(d).all()
    assert 5 <= np.median(d) <= 16  # SPEC section 8: 45-85 ms effective delay at 5.5 ms/tick
    assert info["step_id"].tolist() == [299] * 4
    assert (info["scale"] > 0).all() and info["base"].shape == (4, 2)


def test_learning_mode_ping_pongs_and_counts_reversals_as_boundaries():
    env = make_env("ideal", speed=100, size=50, B=2, mode="learning")
    _e, infos, _ = rollout(env, "echo", 800, seed=1)
    assert env.backend.twin.mode == "learning"
    pids = np.stack([i["path_id"] for i in infos])
    assert pids[-1].min() >= 2  # forward, backward, forward ...
    assert not env.backend.twin.fwd.all() or pids[-1].min() >= 2
