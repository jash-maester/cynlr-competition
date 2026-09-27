"""Actor-side policy (numpy forward pass of the SAC actor) and the weights file the learner publishes.

weights.pt (torch.save, written atomically by the learner):
    {"version": int, "obs_dim": int, "act_dim": int, "actor": actor.state_dict(), "normalizer": RunningNormalizer
     state_dict, "updates": int, "wall": str, "init_log_std": float}
The actor turns it into numpy arrays: a 60->256->256->4 MLP in numpy costs ~20-40 us, well inside a tick, and keeps
torch threads out of the real-time loop.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from chase.online.common import atomic_write_with
from chase.rl.networks import LOG_STD_MAX, LOG_STD_MIN

_ACTS = {"relu": lambda x: np.maximum(x, 0.0), "tanh": np.tanh, "elu": lambda x: np.where(x > 0, x, np.expm1(x))}


def sac_config(c: dict):
    """SACConfig from the `sac` section."""
    from chase.rl.sac import SACConfig

    return SACConfig.from_dict({k: v for k, v in c.items() if k != "init_log_std"})


def make_agent(obs_dim: int, c: dict, seed: int = 0):
    """SAC agent with the zero-initialised actor output (initial policy: a = 0, i.e. echo + size offset) and the
    configured initial exploration std."""
    import torch

    from chase.rl.sac import SAC

    torch.manual_seed(int(seed))
    agent = SAC(obs_dim, 2, sac_config(c))
    last = agent.actor.net[-1]
    with torch.no_grad():
        if c.get("actor_last_layer_zero_init", True):
            last.weight.zero_()
            last.bias.zero_()
        last.bias[2:].fill_(float(c.get("init_log_std", 0.0)))
    return agent


class NumpyActor:
    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]], mean: np.ndarray, std: np.ndarray,
                 clip: float, act_dim: int = 2, activation: str = "relu", version: int = 0) -> None:
        self.layers = [(w.astype(np.float64), b.astype(np.float64)) for w, b in layers]
        self.mean = np.asarray(mean, np.float64)
        self.std = np.asarray(std, np.float64)
        self.clip = float(clip)
        self.act_dim = int(act_dim)
        self.act = _ACTS[activation]
        self.version = int(version)

    @classmethod
    def from_state(cls, actor_sd: dict, norm_sd: dict | None, obs_dim: int, act_dim: int = 2,
                   activation: str = "relu", version: int = 0) -> NumpyActor:
        idx = sorted({int(k.split(".")[1]) for k in actor_sd if k.startswith("net.") and k.endswith(".weight")
                      and np.ndim(_np(actor_sd[k])) == 2})
        layers = [(_np(actor_sd[f"net.{i}.weight"]), _np(actor_sd[f"net.{i}.bias"])) for i in idx]
        if any(k.startswith("net.") and np.ndim(_np(v)) == 1 and int(k.split(".")[1]) not in idx
               for k, v in actor_sd.items()):
            raise ValueError("actor with LayerNorm is not supported by NumpyActor (sac.actor_layer_norm: false)")
        if norm_sd is not None and norm_sd.get("enabled", True):
            mean = np.asarray(norm_sd["mean"], np.float64)
            std = np.sqrt(np.asarray(norm_sd["var"], np.float64) + float(norm_sd["eps"]))
            clip = float(norm_sd["clip"])
        else:
            mean, std, clip = np.zeros(obs_dim), np.ones(obs_dim), float("inf")
        return cls(layers, mean, std, clip, act_dim, activation, version)

    @classmethod
    def initial(cls, obs_dim: int, sac_cfg: dict, seed: int = 0) -> NumpyActor:
        agent = make_agent(obs_dim, sac_cfg, seed)
        return cls.from_state(agent.actor.state_dict(), None, obs_dim, 2, sac_cfg.get("activation", "relu"), 0)

    def _forward(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = np.clip((np.asarray(obs, np.float64) - self.mean) / self.std, -self.clip, self.clip)
        h = z
        for i, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if i < len(self.layers) - 1:
                h = self.act(h)
        mu = h[..., : self.act_dim]
        log_std = np.clip(h[..., self.act_dim:], LOG_STD_MIN, LOG_STD_MAX)
        return mu, log_std

    def __call__(self, obs: np.ndarray, deterministic: bool, rng: np.random.Generator, noise_scale: float = 1.0,
                 max_std: float | None = None) -> np.ndarray:
        """Sampled (or deterministic) action. `noise_scale` scales the executed exploration noise and `max_std`
        caps its std (pre-tanh units), for the exploration schedule (chase/online/explore.py)."""
        mu, log_std = self._forward(obs)
        if deterministic:
            return np.tanh(mu).astype(np.float32)
        std = np.exp(log_std) * float(noise_scale)
        if max_std is not None:
            std = np.minimum(std, float(max_std))
        u = mu + std * rng.standard_normal(mu.shape)
        return np.tanh(u).astype(np.float32)


def _np(v) -> np.ndarray:
    if hasattr(v, "detach"):
        return v.detach().cpu().numpy()
    return np.asarray(v)


def publish_weights(path: str | Path, agent, normalizer, version: int, extra: dict | None = None) -> None:
    import torch

    payload = {"version": int(version), "obs_dim": agent.obs_dim, "act_dim": agent.act_dim,
               "actor": {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()},
               "normalizer": normalizer.state_dict() if normalizer is not None else None,
               "updates": int(agent.n_updates), "wall": time.strftime("%Y-%m-%dT%H:%M:%S"), **(extra or {})}
    atomic_write_with(path, lambda f: torch.save(payload, f))


def load_weights(path: str | Path, activation: str = "relu") -> NumpyActor:
    import torch

    p = torch.load(Path(path), map_location="cpu", weights_only=False)
    return NumpyActor.from_state(p["actor"], p.get("normalizer"), int(p["obs_dim"]), int(p["act_dim"]),
                                 activation, int(p["version"]))
