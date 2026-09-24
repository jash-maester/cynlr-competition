"""Oracle ~ 0 % in ideal (timing/credit chain), echo clearly worse, eval script entry point."""
from __future__ import annotations

import subprocess
import sys

import numpy as np

from tests.envs.conftest import make_env, oracle_env, rollout


def test_oracle_is_zero_percent_in_ideal_on_wide_boxes():
    for speed, size in ((100, 10), (200, 50)):
        env = oracle_env("ideal", speed, size, B=4)
        errs, infos, _ = rollout(env, "oracle", 1400, seed=100_000)
        assert len(errs) >= 8, (speed, size, len(errs))
        assert max(errs) == 0.0, (speed, size, errs)
        # the oracle's command lands on the true target: aligned rewards carry no flags
        flags = [r <= -1.0 for i in infos[100:] for _b, s, r, n in i["aligned"] if n > 0]
        assert not any(flags)


def test_oracle_reaches_target_in_nominal_too():
    env = oracle_env("nominal", 100, 10, B=4)
    errs, _, _ = rollout(env, "oracle", 1400, seed=100_001)
    assert len(errs) >= 8 and np.mean(errs) < 0.5 and np.mean(np.asarray(errs) < 1.0) >= 0.9


def test_echo_is_clearly_worse_than_oracle():
    e_env = make_env("ideal", 200, 50, B=4, action_mode="pure")
    echo, _, _ = rollout(e_env, "echo", 1400, seed=100_000)
    o_env = oracle_env("ideal", 200, 50, B=4)
    orc, _, _ = rollout(o_env, "oracle", 1400, seed=100_000)
    assert len(echo) >= 8 and len(orc) >= 8
    assert np.mean(echo) > 10.0 and np.mean(orc) == 0.0
    # hold and random are also bad; a random policy is worse than echo at a wide box
    r_env = make_env("ideal", 200, 50, B=4)
    rnd, _, _ = rollout(r_env, "random", 1400, seed=100_000)
    assert np.mean(rnd) > np.mean(echo) or np.mean(rnd) > 20.0


def test_eval_script_runs():
    out = subprocess.run(
        [sys.executable, "scripts/eval_policy.py", "--policy", "oracle", "--profile", "ideal", "--speed", "100",
         "--size", "10", "--paths", "4", "--n-envs", "2"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "oracle" in out and "mean=  0.00 %" in out and "pass=100.0 %" in out
