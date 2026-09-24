"""1-D toy tracking env with a known optimal lead: the target moves at a constant per-episode velocity and
the commanded position takes effect ``delay`` steps later, so the optimal command is ``p_t + v * delay``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ToyLeadConfig:
    v_max: float = 0.2
    horizon: int = 30
    delay: int = 1
    p0_range: float = 0.5
    bound: float = 1.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ToyLeadConfig:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class ToyLeadEnv:
    """Batched 1-D lead env (``B`` independent streams, NumPy-vectorised).

    Observation ``[p_t, v_hat_t, a_{t-1}]`` where ``v_hat_t = p_t - p_{t-1}``; action ``a in [-1, 1]`` is the
    commanded absolute position, applied ``delay`` steps later and compared with the target's position at
    that time. The target bounces off ``+-bound``. Reward ``-|error|``. Episodes truncate at ``horizon``;
    ``step`` auto-resets and returns the pre-reset obs in ``info["final_obs"]`` and ``info["abs_error"]``.
    """

    obs_dim = 3
    act_dim = 1

    def __init__(self, num_envs: int, cfg: ToyLeadConfig | None = None, seed: int | None = None) -> None:
        self.cfg = cfg or ToyLeadConfig()
        self.num_envs = int(num_envs)
        self.rng = np.random.default_rng(seed)
        B = self.num_envs
        self.p = np.zeros(B)
        self.p_prev = np.zeros(B)
        self.v = np.zeros(B)
        self.t = np.zeros(B, int)
        self.prev_a = np.zeros(B)
        if self.cfg.delay < 1:
            raise ValueError("delay must be >= 1 (1 = command compared with the target's next position)")
        # commands issued on observing p_t are compared with p_{t+delay}: a queue of delay-1 pending commands
        self.cmd_queue = np.zeros((B, self.cfg.delay - 1))

    def _reset_idx(self, idx: np.ndarray) -> None:
        c = self.cfg
        n = len(idx)
        self.v[idx] = self.rng.uniform(-1.0, 1.0, n) * c.v_max
        self.p[idx] = self.rng.uniform(-c.p0_range, c.p0_range, n)
        self.p_prev[idx] = self.p[idx] - self.v[idx]
        self.t[idx] = 0
        self.prev_a[idx] = 0.0
        # pre-fill the delay queue with "hold at current target" commands
        self.cmd_queue[idx] = self.p[idx][:, None]

    def _obs(self) -> np.ndarray:
        return np.stack([self.p, self.p - self.p_prev, self.prev_a], axis=1).astype(np.float32)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._reset_idx(np.arange(self.num_envs))
        return self._obs(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        c = self.cfg
        a = np.clip(np.asarray(action, np.float64).reshape(self.num_envs), -1.0, 1.0)
        # advance the target with reflection at the bounds
        p_next = self.p + self.v
        hi = p_next > c.bound
        lo = p_next < -c.bound
        p_next = np.where(hi, 2 * c.bound - p_next, p_next)
        p_next = np.where(lo, -2 * c.bound - p_next, p_next)
        self.v = np.where(hi | lo, -self.v, self.v)
        # the command compared with p_{t+1} is the one issued delay-1 steps ago (a itself when delay == 1)
        if self.cmd_queue.shape[1] == 0:
            effective = a
        else:
            effective = self.cmd_queue[:, 0].copy()
            self.cmd_queue = np.concatenate([self.cmd_queue[:, 1:], a[:, None]], axis=1)
        err = np.abs(effective - p_next)
        self.p_prev, self.p = self.p, p_next
        self.prev_a = a
        self.t += 1
        rew = (-err).astype(np.float32)
        trunc = self.t >= c.horizon
        term = np.zeros(self.num_envs, bool)
        final_obs = self._obs()
        if trunc.any():
            self._reset_idx(np.flatnonzero(trunc))
        obs = self._obs()
        return obs, rew, term, trunc, {"final_obs": final_obs, "abs_error": err.astype(np.float32)}
