"""Preallocated NumPy ring buffer for B parallel env streams with optional n-step returns."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch


class ReplayBuffer:
    """Uniform-sampling ring buffer over ``capacity`` transitions.

    Stored fields: ``obs, act, rew, next_obs, done, disc`` where ``disc = gamma ** m`` is the discount
    to apply to the bootstrap value (``m`` = number of rewards summed, ``m <= n``), and ``done`` is the
    *terminal* flag of the last transition in the window (truncations never set it).

    n-step returns are computed at insertion time, per env stream. ``add`` must be called once per env
    step with arrays of leading size ``B``; ``episode_end`` marks streams that were reset after this step
    (terminated or truncated) so that pending windows are flushed with truncated horizons.
    """

    def __init__(
        self,
        capacity: int,
        obs_shape: Sequence[int],
        act_shape: Sequence[int],
        n_envs: int,
        n_step: int = 1,
        gamma: float = 0.99,
        seed: int | None = None,
        obs_dtype: np.dtype = np.float32,
    ) -> None:
        if n_step < 1:
            raise ValueError("n_step must be >= 1")
        self.capacity = int(capacity)
        self.obs_shape = tuple(obs_shape)
        self.act_shape = tuple(act_shape)
        self.n_envs = int(n_envs)
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self.obs = np.zeros((capacity, *self.obs_shape), dtype=obs_dtype)
        self.next_obs = np.zeros((capacity, *self.obs_shape), dtype=obs_dtype)
        self.act = np.zeros((capacity, *self.act_shape), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.disc = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)
        # per-env pending windows for n-step: list of (obs, act, rew)
        self._pending: list[list[tuple[np.ndarray, np.ndarray, float]]] = [[] for _ in range(self.n_envs)]

    def __len__(self) -> int:
        return self.size

    # ------------------------------------------------------------------ insertion
    def _write(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        next_obs: np.ndarray,
        done: np.ndarray,
        disc: np.ndarray,
    ) -> None:
        """Write ``k`` finished transitions, handling ring wraparound."""
        k = obs.shape[0]
        if k == 0:
            return
        idx = (self.ptr + np.arange(k)) % self.capacity
        self.obs[idx] = obs
        self.act[idx] = act
        self.rew[idx] = rew
        self.next_obs[idx] = next_obs
        self.done[idx] = done
        self.disc[idx] = disc
        self.ptr = int((self.ptr + k) % self.capacity)
        self.size = int(min(self.size + k, self.capacity))

    def add(
        self,
        obs: np.ndarray,
        act: np.ndarray,
        rew: np.ndarray,
        next_obs: np.ndarray,
        done_bootstrap: np.ndarray,
        episode_end: np.ndarray | None = None,
    ) -> None:
        """Add one batched env step. ``done_bootstrap`` = terminated (not truncated)."""
        obs = np.asarray(obs)
        act = np.asarray(act, dtype=np.float32)
        rew = np.asarray(rew, dtype=np.float32).reshape(-1)
        next_obs = np.asarray(next_obs)
        done = np.asarray(done_bootstrap, dtype=np.float32).reshape(-1)
        if obs.shape[0] != self.n_envs:
            raise ValueError(f"expected leading dim {self.n_envs}, got {obs.shape[0]}")
        if episode_end is None:
            ep_end = done > 0.5
        else:
            ep_end = np.asarray(episode_end, dtype=bool).reshape(-1) | (done > 0.5)

        if self.n_step == 1:
            self._write(obs, act, rew, next_obs, done, np.full(self.n_envs, self.gamma, np.float32))
            return

        out_obs, out_act, out_rew, out_next, out_done, out_disc = [], [], [], [], [], []
        for i in range(self.n_envs):
            pend = self._pending[i]
            pend.append((obs[i].copy(), act[i].copy(), float(rew[i])))
            if ep_end[i]:
                # flush every pending window; each ends at this transition with a truncated horizon
                for j, (o0, a0, _) in enumerate(pend):
                    m = len(pend) - j
                    ret = 0.0
                    for k in range(m):
                        ret += (self.gamma**k) * pend[j + k][2]
                    out_obs.append(o0)
                    out_act.append(a0)
                    out_rew.append(ret)
                    out_next.append(next_obs[i])
                    out_done.append(done[i])
                    out_disc.append(self.gamma**m)
                pend.clear()
            elif len(pend) == self.n_step:
                o0, a0, _ = pend[0]
                ret = 0.0
                for k in range(self.n_step):
                    ret += (self.gamma**k) * pend[k][2]
                out_obs.append(o0)
                out_act.append(a0)
                out_rew.append(ret)
                out_next.append(next_obs[i])
                out_done.append(0.0)
                out_disc.append(self.gamma**self.n_step)
                pend.pop(0)
        if out_obs:
            self._write(
                np.stack(out_obs),
                np.stack(out_act),
                np.asarray(out_rew, np.float32),
                np.stack(out_next),
                np.asarray(out_done, np.float32),
                np.asarray(out_disc, np.float32),
            )

    # ------------------------------------------------------------------ sampling
    def sample(self, batch_size: int, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        """Uniformly sample ``batch_size`` transitions as float32 tensors on ``device``."""
        if self.size == 0:
            raise RuntimeError("cannot sample from an empty buffer")
        idx = self.rng.integers(0, self.size, size=batch_size)
        dev = torch.device(device)
        return {
            "obs": torch.as_tensor(self.obs[idx], dtype=torch.float32, device=dev),
            "act": torch.as_tensor(self.act[idx], device=dev),
            "rew": torch.as_tensor(self.rew[idx], device=dev),
            "next_obs": torch.as_tensor(self.next_obs[idx], dtype=torch.float32, device=dev),
            "done": torch.as_tensor(self.done[idx], device=dev),
            "disc": torch.as_tensor(self.disc[idx], device=dev),
        }
