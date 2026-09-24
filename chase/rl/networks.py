"""Neural network building blocks for SAC: MLP, tanh-Gaussian actor, twin Q critics."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def mlp(
    in_dim: int,
    hidden: Sequence[int],
    out_dim: int,
    activation: str = "relu",
    layer_norm: bool = False,
) -> nn.Sequential:
    """Build an MLP ``in_dim -> hidden... -> out_dim`` with a linear output layer.

    ``layer_norm`` inserts LayerNorm after every hidden linear layer (before the activation).
    """
    acts = {"relu": nn.ReLU, "tanh": nn.Tanh, "elu": nn.ELU, "gelu": nn.GELU, "silu": nn.SiLU}
    if activation not in acts:
        raise ValueError(f"unknown activation {activation!r}; choose from {sorted(acts)}")
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(acts[activation]())
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class TanhGaussianActor(nn.Module):
    """Squashed-Gaussian policy: ``a = tanh(mu + std * eps)`` with the tanh log-det correction.

    The output layer produces ``[mu, log_std]``; ``log_std`` is clamped to ``[LOG_STD_MIN, LOG_STD_MAX]``.
    With ``last_layer_zero_init=True`` the output layer weights and the ``mu`` bias are zeroed so the
    initial deterministic action is exactly 0 (residual policies); ``log_std`` bias is set to ``init_log_std``.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: Sequence[int] = (256, 256),
        activation: str = "relu",
        layer_norm: bool = False,
        last_layer_zero_init: bool = False,
        init_log_std: float = 0.0,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        # stored as attributes (not module globals) so the module is TorchScript-able
        self.log_std_min = float(LOG_STD_MIN)
        self.log_std_max = float(LOG_STD_MAX)
        self.net = mlp(obs_dim, hidden, 2 * act_dim, activation, layer_norm)
        if last_layer_zero_init:
            last = self.net[-1]
            assert isinstance(last, nn.Linear)
            with torch.no_grad():
                last.weight.zero_()
                last.bias.zero_()
                last.bias[act_dim:].fill_(float(init_log_std))

    def _dist_params(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(obs)
        mu, log_std = out[..., : self.act_dim], out[..., self.act_dim :]
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mu, log_std

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action ``tanh(mu)``. This is the path exported to TorchScript."""
        mu, _ = self._dist_params(obs)
        return torch.tanh(mu)

    def sample(
        self, obs: torch.Tensor, deterministic: bool = False, with_logprob: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Reparameterised sample and its log-prob (summed over action dims), or ``tanh(mu)`` if deterministic."""
        mu, log_std = self._dist_params(obs)
        if deterministic:
            return torch.tanh(mu), None
        std = log_std.exp()
        u = mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        if not with_logprob:
            return a, None
        # log N(u; mu, std) - sum log(1 - tanh(u)^2); the latter written in a numerically stable form:
        # log(1 - tanh(u)^2) = 2 * (log 2 - u - softplus(-2u))
        log_normal = (-0.5 * ((u - mu) / std) ** 2 - log_std - _HALF_LOG_2PI).sum(-1)
        log_det = (2.0 * (math.log(2.0) - u - nn.functional.softplus(-2.0 * u))).sum(-1)
        return a, log_normal - log_det

    def log_prob(self, obs: torch.Tensor, act: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Log-prob of a given squashed action (uses atanh; clipped for stability)."""
        mu, log_std = self._dist_params(obs)
        a = act.clamp(-1 + eps, 1 - eps)
        u = torch.atanh(a)
        std = log_std.exp()
        log_normal = (-0.5 * ((u - mu) / std) ** 2 - log_std - _HALF_LOG_2PI).sum(-1)
        log_det = torch.log1p(-a * a).sum(-1)
        return log_normal - log_det


class TwinQ(nn.Module):
    """Two independent Q networks ``Q_i(obs, act)``; returns a tuple of ``[N]`` tensors."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: Sequence[int] = (256, 256),
        activation: str = "relu",
        layer_norm: bool = True,
    ) -> None:
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, hidden, 1, activation, layer_norm)
        self.q2 = mlp(obs_dim + act_dim, hidden, 1, activation, layer_norm)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)
