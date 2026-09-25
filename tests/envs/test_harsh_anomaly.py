"""Regression: the env's command clamp must follow the client's pane knowledge, not the nominal 1520 x 1170 pane.

Before 2026-09-26 ``ChaseEnv.command_from_action`` clipped every command to the nominal pane's inset box
(x <= 1492, y <= 1142).  With ``pane_random`` (harsh / ood) panes up to 1900 x 1200 px, blue was pinned at the
nominal edge while green went on: 15-62 % Error % per path even for the oracle (chase/envs/NOTES_harsh_anomaly.md).
"""
from __future__ import annotations

import copy

import numpy as np

from chase.envs.chase_env import ChaseEnv
from chase.envs.policies import oracle_base
from chase.sim.core import load_spec
from chase.sim.timing import load_profiles


def _wide_pane_env(B: int = 4) -> ChaseEnv:
    spec = copy.deepcopy(load_spec("configs/spec.yaml"))
    spec["geometry"]["pane_w"]["range"] = [1880, 1900]  # nominal value stays 1520 (the client's guess)
    spec["geometry"]["pane_h"]["range"] = [1150, 1170]
    prof = {**load_profiles("configs/sim_profiles.yaml")["ideal"], "pane_random": True}
    return ChaseEnv(n_envs=B, profile="ideal", speed=100, size=50, action_mode="residual", base_fn=oracle_base,
                    command_clock_ms=5.5, spec_dict=spec, profile_dict=prof)


def test_clip_edge_grows_with_observed_green():
    env = _wide_pane_env(B=2)
    env.reset(seed=3)
    nominal_hi = env.box_hi.copy()
    assert np.array_equal(env.clip_hi(), np.broadcast_to(nominal_hi, (2, 2)))  # nothing seen beyond: nominal edge
    env.obs_builder.gmax[0] = [1800, 1100]
    hi = env.clip_hi()
    assert hi[0].tolist() == [1800, nominal_hi[1]] and hi[1].tolist() == nominal_hi.tolist()
    cmd, *_ = env.command_from_action(np.ones((2, env.act_dim)))  # push far right / down
    assert cmd[0, 0] <= 1800 and cmd[1, 0] <= nominal_hi[0]


def test_oracle_follows_green_past_the_nominal_edge():
    env = _wide_pane_env(B=4)
    env.reset(seed=3)
    assert (env.backend.twin.pane_w > 1520 + 300).all()
    errs, blue_max = [], 0
    for _ in range(3000):
        _o, _r, _te, _tr, info = env.step(np.zeros((env.B, env.act_dim)))
        errs.extend(e for _b, _p, e, _n in info["path_done"])
        blue_max = max(blue_max, int(env.backend.twin.blue_pos[:, 0].max()))
    # the old fixed clamp could never put blue beyond x = 1492 (measured then: mean 3.7 %, worst path 56.7 %)
    assert blue_max > int(env.box_hi[0]) + 200
    assert len(errs) >= 30
    assert np.mean(errs) < 1.5 and max(errs) < 20.0  # left: the first excursions past the observed extremes
