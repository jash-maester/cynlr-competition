"""Shared helpers for the env tests."""
from __future__ import annotations

import numpy as np
import pytest

from chase.envs.chase_env import ChaseEnv
from chase.envs.policies import make_policy, oracle_base


def make_env(profile="ideal", speed=200, size=50, B=4, **kw) -> ChaseEnv:
    return ChaseEnv(n_envs=B, profile=profile, speed=speed, size=size, **kw)


def rollout(env: ChaseEnv, policy_name: str, n_steps: int, seed: int = 1):
    """Run a policy; returns (per-path error % list, list of infos, final obs)."""
    pol = make_policy(policy_name, seed)
    obs, _ = env.reset(seed=seed)
    errs, infos = [], []
    for _ in range(n_steps):
        a = pol.act(obs, env)
        obs, _r, _term, _trunc, info = env.step(a)
        errs.extend(e for _b, _p, e, _n in info["path_done"])
        infos.append(info)
    return errs, infos, obs


def oracle_env(profile="ideal", speed=200, size=50, B=4, **kw) -> ChaseEnv:
    return make_env(profile, speed, size, B, action_mode="residual", base_fn=oracle_base, **kw)


@pytest.fixture
def np_seed():
    np.random.seed(0)
