"""Soft Actor-Critic (Haarnoja et al. 2018, automatic temperature) in pure PyTorch."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from chase.rl.networks import TanhGaussianActor, TwinQ
from chase.rl.normalizer import RunningNormalizer


@dataclass
class SACConfig:
    """All SAC hyperparameters. Numbers come from ``configs/sac_*.yaml``; the defaults mirror plans/04."""

    hidden: tuple[int, ...] = (256, 256)
    activation: str = "relu"
    critic_layer_norm: bool = True
    actor_layer_norm: bool = False
    actor_last_layer_zero_init: bool = False
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    tau: float = 0.005
    init_alpha: float = 1.0
    target_entropy: float | None = None  # None -> -act_dim
    auto_alpha: bool = True
    max_grad_norm: float | None = None
    prior_weight: float = 0.0  # > 0: actor loss += w * E|a|^2 over sampled actions: pulls both the mean and the
    #   spread toward the a = 0 prior (live agent: echo), so an early, flat critic cannot inflate the noise

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SACConfig:
        d = dict(d)
        if "hidden" in d:
            d["hidden"] = tuple(int(h) for h in d["hidden"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class _ScriptableActor(nn.Module):
    """Deterministic actor with observation normalisation baked in; the TorchScript export target."""

    def __init__(self, actor: TanhGaussianActor, mean: torch.Tensor, std: torch.Tensor, clip: float) -> None:
        super().__init__()
        self.actor = copy.deepcopy(actor).eval()
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", std.clone())
        self.clip = float(clip)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        z = torch.clamp((obs - self.mean) / self.std, -self.clip, self.clip)
        return self.actor(z)


class SAC:
    """SAC agent: ``act`` for rollouts, ``update`` on replay batches, save/load, TorchScript export.

    Observations passed to ``act``/``update`` are expected to be already normalised by the trainer.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        cfg: SACConfig | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.cfg = cfg or SACConfig()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.device = torch.device(device)
        c = self.cfg
        self.actor = TanhGaussianActor(
            obs_dim, act_dim, c.hidden, c.activation, c.actor_layer_norm, c.actor_last_layer_zero_init
        ).to(self.device)
        self.critic = TwinQ(obs_dim, act_dim, c.hidden, c.activation, c.critic_layer_norm).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)
        self.log_alpha = torch.tensor(
            float(np.log(c.init_alpha)), dtype=torch.float32, device=self.device, requires_grad=True
        )
        self.target_entropy = float(-act_dim if c.target_entropy is None else c.target_entropy)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=c.lr_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=c.lr_critic)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=c.lr_alpha)
        self.n_updates = 0

    # ------------------------------------------------------------------ acting
    @property
    def alpha(self) -> float:
        return float(self.log_alpha.exp().item())

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Action(s) in ``[-1, 1]`` for ``obs`` of shape ``[obs_dim]`` or ``[B, obs_dim]``."""
        o = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
        single = o.ndim == 1
        if single:
            o = o.unsqueeze(0)
        a, _ = self.actor.sample(o, deterministic=deterministic, with_logprob=False)
        a = a.cpu().numpy()
        return a[0] if single else a

    # ------------------------------------------------------------------ learning
    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """One gradient step on critic, actor and temperature; then Polyak-update the target critic.

        ``batch`` must hold ``obs, act, rew, next_obs, done`` and ``disc`` (= gamma^n from the replay buffer).
        """
        c = self.cfg
        obs, act, rew = batch["obs"], batch["act"], batch["rew"]
        next_obs, done, disc = batch["next_obs"], batch["done"], batch["disc"]
        alpha = self.log_alpha.exp().detach()

        # --- critic: clipped double-Q target
        with torch.no_grad():
            next_a, next_logp = self.actor.sample(next_obs)
            tq1, tq2 = self.critic_target(next_obs, next_a)
            target_v = torch.min(tq1, tq2) - alpha * next_logp
            y = rew + disc * (1.0 - done) * target_v
        q1, q2 = self.critic(obs, act)
        critic_loss = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        if c.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.critic.parameters(), c.max_grad_norm)
        self.critic_opt.step()

        # --- actor
        pi_a, logp = self.actor.sample(obs)
        for p in self.critic.parameters():
            p.requires_grad_(False)
        pq1, pq2 = self.critic(obs, pi_a)
        for p in self.critic.parameters():
            p.requires_grad_(True)
        actor_loss = (alpha * logp - torch.min(pq1, pq2)).mean()
        if c.prior_weight > 0:
            actor_loss = actor_loss + c.prior_weight * pi_a.pow(2).sum(-1).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        if c.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.actor.parameters(), c.max_grad_norm)
        self.actor_opt.step()

        # --- temperature
        alpha_loss = torch.zeros((), device=self.device)
        if c.auto_alpha:
            alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()

        # --- Polyak
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
                pt.mul_(1.0 - c.tau).add_(p, alpha=c.tau)
        self.n_updates += 1

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha_loss": float(alpha_loss.item()),
            "alpha": float(alpha.item()),
            "entropy": float(-logp.mean().item()),
            "q1_mean": float(q1.mean().item()),
            "q_target_mean": float(y.mean().item()),
            "q_abs_max": float(q1.abs().max().item()),
        }

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> dict[str, Any]:
        return {
            "cfg": asdict(self.cfg),
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "alpha_opt": self.alpha_opt.state_dict(),
            "n_updates": self.n_updates,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.critic_target.load_state_dict(state["critic_target"])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"].to(self.device))
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])
        self.alpha_opt.load_state_dict(state["alpha_opt"])
        self.n_updates = int(state.get("n_updates", 0))

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        """Save agent (and optional extra state, e.g. the normaliser) to ``path``."""
        payload = {"agent": self.state_dict(), "extra": extra or {}}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    def load(self, path: str | Path) -> dict[str, Any]:
        """Load agent weights/optimisers from ``path``; returns the ``extra`` dict saved alongside."""
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.load_state_dict(payload["agent"])
        return payload.get("extra", {})

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: torch.device | str = "cpu") -> tuple[SAC, dict[str, Any]]:
        payload = torch.load(path, map_location=device, weights_only=False)
        st = payload["agent"]
        agent = cls(st["obs_dim"], st["act_dim"], SACConfig.from_dict(st["cfg"]), device)
        agent.load_state_dict(st)
        return agent, payload.get("extra", {})

    # ------------------------------------------------------------------ export
    def scriptable_actor(self, normalizer: RunningNormalizer | None = None) -> nn.Module:
        """CPU deterministic actor module with (optional) normalisation baked in."""
        if normalizer is None:
            mean = torch.zeros(self.obs_dim)
            std = torch.ones(self.obs_dim)
            clip = float("inf")
        else:
            mean, std = normalizer.torch_stats("cpu")
            clip = normalizer.clip
        return _ScriptableActor(self.actor.cpu() if self.device.type == "cpu" else copy.deepcopy(self.actor).cpu(),
                                mean.reshape(-1), std.reshape(-1), clip)

    def export_torchscript(self, path: str | Path, normalizer: RunningNormalizer | None = None) -> torch.jit.ScriptModule:
        """Script the deterministic actor (``tanh(mu)``) and save it to ``path``."""
        module = self.scriptable_actor(normalizer)
        scripted = torch.jit.script(module)
        scripted = torch.jit.freeze(scripted.eval())
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        scripted.save(str(path))
        return scripted


def polyak_distance(a: nn.Module, b: nn.Module) -> float:
    """Sum of absolute parameter differences between two modules (test helper)."""
    return float(sum((pa - pb).abs().sum().item() for pa, pb in zip(a.parameters(), b.parameters())))


__all__: Sequence[str] = ("SAC", "SACConfig", "polyak_distance")
