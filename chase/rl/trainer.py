"""Generic SAC training loop over a batched env (``reset() -> (obs, info)``, ``step(a) -> (obs, r, term, trunc, info)``
with ``[B, ...]`` arrays, auto-resetting inside ``step`` and exposing the pre-reset observation as
``info["final_obs"]``)."""

from __future__ import annotations

import csv
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import gymnasium as gym
import numpy as np
import torch

from chase.rl.normalizer import RunningNormalizer
from chase.rl.replay import ReplayBuffer
from chase.rl.sac import SAC, SACConfig


class BatchedEnv(Protocol):
    """Minimal batched env interface used by :class:`Trainer`."""

    num_envs: int
    obs_dim: int
    act_dim: int

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]: ...

    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]: ...


class GymVecEnv:
    """Batch ``B`` single Gymnasium envs; actions in ``[-1, 1]`` are rescaled to the env's Box bounds.

    Sub-envs auto-reset inside ``step``; the true terminal observation is returned in ``info["final_obs"]``
    (shape ``[B, obs_dim]``, equal to the new obs for envs that did not end).
    """

    def __init__(self, make_env: Callable[[], gym.Env], num_envs: int) -> None:
        self.envs = [make_env() for _ in range(num_envs)]
        self.num_envs = int(num_envs)
        space = self.envs[0].observation_space
        aspace = self.envs[0].action_space
        assert isinstance(space, gym.spaces.Box) and isinstance(aspace, gym.spaces.Box)
        self.obs_dim = int(np.prod(space.shape))
        self.act_dim = int(np.prod(aspace.shape))
        self.act_low = aspace.low.astype(np.float32).reshape(-1)
        self.act_high = aspace.high.astype(np.float32).reshape(-1)
        self._act_shape = aspace.shape

    def _scale(self, a: np.ndarray) -> np.ndarray:
        a = np.clip(a, -1.0, 1.0)
        return (self.act_low + 0.5 * (a + 1.0) * (self.act_high - self.act_low)).reshape(self._act_shape)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        obs = []
        for i, e in enumerate(self.envs):
            o, _ = e.reset(seed=None if seed is None else seed + i)
            obs.append(np.asarray(o, np.float32).reshape(-1))
        return np.stack(obs), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        B = self.num_envs
        obs = np.zeros((B, self.obs_dim), np.float32)
        final = np.zeros((B, self.obs_dim), np.float32)
        rew = np.zeros(B, np.float32)
        term = np.zeros(B, bool)
        trunc = np.zeros(B, bool)
        for i, e in enumerate(self.envs):
            o, r, te, tr, _ = e.step(self._scale(np.asarray(action[i], np.float32).reshape(-1)))
            o = np.asarray(o, np.float32).reshape(-1)
            final[i] = o
            rew[i], term[i], trunc[i] = r, te, tr
            if te or tr:
                o, _ = e.reset()
                o = np.asarray(o, np.float32).reshape(-1)
            obs[i] = o
        return obs, rew, term, trunc, {"final_obs": final}


@dataclass
class TrainConfig:
    """Training-loop hyperparameters (see ``configs/sac_default.yaml``)."""

    total_steps: int = 30_000  # env steps summed over all B envs
    n_envs: int = 4
    warmup_steps: int = 1_000  # random-action steps (summed over envs)
    utd: float = 1.0  # gradient updates per env step (summed over envs); may be fractional
    batch_size: int = 256
    buffer_size: int = 1_000_000
    gamma: float = 0.99
    n_step: int = 1
    obs_norm: bool = True
    obs_norm_clip: float = 10.0
    eval_every: int = 2_000
    eval_episodes: int = 4
    checkpoint_every: int = 10_000
    log_every: int = 500
    log_dir: str = "runs/sac"
    tensorboard: bool = False
    seed: int = 0
    device: str = "cpu"  # "cpu" | "mps" | "cuda" | "auto"
    eval_info_keys: tuple[str, ...] = ()  # per-env scalar info keys averaged during eval
    eval_seed: int = 100_000  # eval seeds >= 100000 are never used in training

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrainConfig:
        d = dict(d)
        if "eval_info_keys" in d:
            d["eval_info_keys"] = tuple(d["eval_info_keys"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def select_device(name: str) -> torch.device:
    """``cpu`` (default), ``mps``/``cuda`` if available, or ``auto``."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class _CsvLogger:
    """CSV logger that tolerates rows with a growing key set (rewrites the file when new columns appear)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.fields: list[str] = []
        self.rows: list[dict[str, Any]] = []

    def log(self, row: dict[str, Any]) -> None:
        self.rows.append(dict(row))
        new_keys = [k for k in row if k not in self.fields]
        if new_keys:
            self.fields.extend(new_keys)
            self._rewrite()
        else:
            with open(self.path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=self.fields, restval="").writerow(row)

    def _rewrite(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.fields, restval="")
            w.writeheader()
            w.writerows(self.rows)

    def close(self) -> None:
        return None


class Trainer:
    """Collect with B envs -> UTD updates -> periodic deterministic eval -> checkpoints/logs."""

    def __init__(
        self,
        env: BatchedEnv,
        eval_env: BatchedEnv,
        sac_cfg: SACConfig,
        train_cfg: TrainConfig,
        progress_fn: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.env = env
        self.eval_env = eval_env
        self.tc = train_cfg
        seed_everything(train_cfg.seed)
        self.device = select_device(train_cfg.device)
        self.obs_dim, self.act_dim = env.obs_dim, env.act_dim
        self.agent = SAC(self.obs_dim, self.act_dim, sac_cfg, self.device)
        self.norm = RunningNormalizer((self.obs_dim,), clip=train_cfg.obs_norm_clip, enabled=train_cfg.obs_norm)
        self.buffer = ReplayBuffer(
            train_cfg.buffer_size,
            (self.obs_dim,),
            (self.act_dim,),
            env.num_envs,
            n_step=train_cfg.n_step,
            gamma=train_cfg.gamma,
            seed=train_cfg.seed,
        )
        self.rng = np.random.default_rng(train_cfg.seed)
        self.log_dir = Path(train_cfg.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.train_log = _CsvLogger(self.log_dir / "train.csv")
        self.eval_log = _CsvLogger(self.log_dir / "eval.csv")
        self.tb = None
        if train_cfg.tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.tb = SummaryWriter(str(self.log_dir))
        self.progress_fn = progress_fn
        self.step = 0
        self.eval_history: list[dict[str, float]] = []
        self.best_eval = -float("inf")

    # ------------------------------------------------------------------ eval
    @torch.no_grad()
    def evaluate(self, n_episodes: int | None = None, seed: int | None = None) -> dict[str, float]:
        """Deterministic rollouts with a frozen normaliser; returns mean return / length (+ info keys)."""
        n_episodes = n_episodes or self.tc.eval_episodes
        env = self.eval_env
        was_frozen = self.norm.frozen
        self.norm.freeze()
        obs, _ = env.reset(seed=self.tc.eval_seed if seed is None else seed)
        B = env.num_envs
        ep_ret = np.zeros(B)
        ep_len = np.zeros(B, int)
        info_acc = {k: [] for k in self.tc.eval_info_keys}
        returns: list[float] = []
        lengths: list[int] = []
        while len(returns) < n_episodes:
            a = self.agent.act(self.norm.normalize(obs), deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            ep_ret += r
            ep_len += 1
            for k, acc in info_acc.items():
                if k in info:
                    acc.append(np.asarray(info[k], np.float64).reshape(-1))
            done = term | trunc
            for i in np.flatnonzero(done):
                returns.append(float(ep_ret[i]))
                lengths.append(int(ep_len[i]))
                ep_ret[i] = 0.0
                ep_len[i] = 0
        if not was_frozen:
            self.norm.unfreeze()
        out = {"eval_return": float(np.mean(returns[:n_episodes])), "eval_len": float(np.mean(lengths[:n_episodes]))}
        for k, v in info_acc.items():
            if v:
                out[f"eval_{k}"] = float(np.mean(np.concatenate(v)))
        return out

    # ------------------------------------------------------------------ train
    def _checkpoint(self, name: str) -> Path:
        path = self.log_dir / name
        self.agent.save(path, extra={"normalizer": self.norm.state_dict(), "step": self.step})
        return path

    def _record(self, logger: _CsvLogger, row: dict[str, Any], prefix: str) -> None:
        logger.log(row)
        if self.tb is not None:
            for k, v in row.items():
                if isinstance(v, (int, float)) and k != "step":
                    self.tb.add_scalar(f"{prefix}/{k}", v, self.step)

    def train(self) -> dict[str, Any]:
        """Run to ``total_steps``; returns a summary with the eval history and wall time."""
        tc = self.tc
        B = self.env.num_envs
        t0 = time.time()
        obs, _ = self.env.reset(seed=tc.seed)
        self.norm.update(obs)
        ep_ret = np.zeros(B)
        recent_returns: list[float] = []
        update_debt = 0.0
        stats: dict[str, float] = {}
        next_eval = tc.eval_every
        next_ckpt = tc.checkpoint_every
        next_log = tc.log_every

        while self.step < tc.total_steps:
            if self.step < tc.warmup_steps:
                a = self.rng.uniform(-1.0, 1.0, size=(B, self.act_dim)).astype(np.float32)
            else:
                a = self.agent.act(self.norm.normalize(obs), deterministic=False)
            next_obs, r, term, trunc, info = self.env.step(a)
            ep_end = term | trunc
            true_next = np.asarray(info.get("final_obs", next_obs), np.float32)
            # buffer stores raw (un-normalised) obs; normalisation is applied at sample time
            self.buffer.add(obs, a, r, true_next, term.astype(np.float32), ep_end)
            self.norm.update(next_obs)
            ep_ret += r
            for i in np.flatnonzero(ep_end):
                recent_returns.append(float(ep_ret[i]))
                ep_ret[i] = 0.0
            obs = next_obs
            self.step += B

            if self.step >= tc.warmup_steps and len(self.buffer) >= tc.batch_size:
                update_debt += tc.utd * B
                while update_debt >= 1.0:
                    batch = self.buffer.sample(tc.batch_size, self.device)
                    batch["obs"] = self._norm_t(batch["obs"])
                    batch["next_obs"] = self._norm_t(batch["next_obs"])
                    stats = self.agent.update(batch)
                    update_debt -= 1.0

            if self.step >= next_log:
                next_log += tc.log_every
                row = {
                    "step": self.step,
                    "time": round(time.time() - t0, 1),
                    "train_return": float(np.mean(recent_returns[-20:])) if recent_returns else float("nan"),
                    **stats,
                }
                self._record(self.train_log, row, "train")
                if self.progress_fn:
                    self.progress_fn(row)
            if self.step >= next_eval:
                next_eval += tc.eval_every
                ev = self.evaluate()
                ev = {"step": self.step, "time": round(time.time() - t0, 1), **ev}
                self.eval_history.append(ev)
                self._record(self.eval_log, ev, "eval")
                if ev["eval_return"] > self.best_eval:
                    self.best_eval = ev["eval_return"]
                    self._checkpoint("best.pt")
                if self.progress_fn:
                    self.progress_fn(ev)
            if self.step >= next_ckpt:
                next_ckpt += tc.checkpoint_every
                self._checkpoint("latest.pt")

        self._checkpoint("latest.pt")
        self.train_log.close()
        self.eval_log.close()
        if self.tb is not None:
            self.tb.close()
        return {"steps": self.step, "wall_time": time.time() - t0, "eval_history": self.eval_history}

    def _norm_t(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise a batch tensor with the current running stats (identity when disabled)."""
        if not self.norm.enabled:
            return x
        mean, std = self.norm.torch_stats(self.device)
        return torch.clamp((x - mean) / std, -self.norm.clip, self.norm.clip)


__all__: Sequence[str] = ("BatchedEnv", "GymVecEnv", "TrainConfig", "Trainer", "seed_everything", "select_device")
