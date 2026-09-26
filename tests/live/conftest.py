"""Synthetic SAC run dirs (config.yaml + latest.pt) for the live-policy tests: no dependency on runs/."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
REAL_RUN = REPO / "runs" / "sanity4_nominal_s200z50_seed0_5f04bc"

BASE_ENV = {
    "profile": "nominal", "curriculum": None, "speed": 200, "size": 50, "command_clock_ms": 5.5,
    "command_clock_jitter_ms": 0.0, "action_mode": "residual", "base": "lead", "base_kw": {}, "base_tuned": True,
    "sync_base": True, "reward_mode": "aligned", "lam": 0.1, "n_envs": 1, "reset_every_steps": 0,
    "features": None, "env_kw": {},
}
VARIANTS = {
    "residual": {},
    "residual_delay_guardobs": {"delay_features": {"enabled": True}, "env_kw": {"guard_obs": True},
                                "features": {"flag_history": 8, "base_diag": ["d_hat_ms", "inflight"]}},
    "pure": {"action_mode": "pure", "delay_features": True},
}


def make_run(root: Path, variant: str = "residual", seed: int = 0, scale_mult: float = 0.5,
             env_over: dict | None = None, n_norm: int = 300) -> Path:
    """A run dir whose actor is randomly initialised (non-zero output layer: the residual matters) and whose
    frozen normaliser holds statistics of a short base rollout.  ``env_over``: extra env-section keys (a variant
    not in :data:`VARIANTS`, named ``variant``)."""
    from chase.rl.normalizer import RunningNormalizer
    from chase.rl.residual import EnvSpec, build_env
    from chase.rl.sac import SAC, SACConfig

    env_cfg = {**BASE_ENV, **(VARIANTS[variant] if env_over is None else env_over)}
    rd = root / f"synthetic_{variant}_seed{seed}"
    rd.mkdir(parents=True, exist_ok=True)
    cfg = {"env": env_cfg, "residual": {"scale_mult": scale_mult}, "sac": {"hidden": [64, 64]},
           "train": {"seed": seed}, "run": {"run_id": rd.name, "tag": f"synthetic_{variant}"}}
    (rd / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = build_env(EnvSpec.from_dict(env_cfg), 1, "nominal")
    norm = RunningNormalizer((env.obs_dim,))
    obs, _ = env.reset(seed=seed + 7)
    for _ in range(n_norm):
        norm.update(obs)
        obs, *_ = env.step(np.zeros((1, env.act_dim), np.float32))
    norm.freeze()
    torch.manual_seed(seed)
    agent = SAC(env.obs_dim, env.act_dim, SACConfig(hidden=(64, 64)))  # default init: a visible residual
    agent.save(rd / "latest.pt", extra={"normalizer": norm.state_dict(), "step": 123})
    return rd


@pytest.fixture(scope="session")
def synthetic_runs(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("runs")
    return {v: make_run(root, v) for v in VARIANTS}
