"""Running mean/std observation normaliser (batched Welford / Chan parallel update)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch


class RunningNormalizer:
    """Tracks per-feature mean and variance of observations; ``freeze()`` stops updates for eval."""

    def __init__(self, shape: Sequence[int], eps: float = 1e-8, clip: float = 10.0, enabled: bool = True) -> None:
        self.shape = tuple(shape)
        self.eps = float(eps)
        self.clip = float(clip)
        self.enabled = bool(enabled)
        self.mean = np.zeros(self.shape, dtype=np.float64)
        self.var = np.ones(self.shape, dtype=np.float64)
        self.count = 0.0
        self.frozen = False

    def update(self, x: np.ndarray) -> None:
        """Update statistics with a batch ``x[B, *shape]`` (no-op when frozen or disabled)."""
        if self.frozen or not self.enabled:
            return
        x = np.asarray(x, dtype=np.float64).reshape(-1, *self.shape)
        b = x.shape[0]
        if b == 0:
            return
        batch_mean = x.mean(0)
        batch_var = x.var(0)
        delta = batch_mean - self.mean
        tot = self.count + b
        new_mean = self.mean + delta * (b / tot)
        m_a = self.var * self.count
        m_b = batch_var * b
        m2 = m_a + m_b + delta**2 * (self.count * b / tot)
        self.mean = new_mean
        self.var = m2 / tot
        self.count = tot

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.var + self.eps)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        """Return ``clip((x - mean) / std)`` as float32; identity when disabled."""
        if not self.enabled:
            return np.asarray(x, dtype=np.float32)
        z = (np.asarray(x, dtype=np.float64) - self.mean) / self.std
        return np.clip(z, -self.clip, self.clip).astype(np.float32)

    def freeze(self) -> None:
        self.frozen = True

    def unfreeze(self) -> None:
        self.frozen = False

    def torch_stats(self, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """``(mean, std)`` float32 tensors, e.g. for baking into an exported actor."""
        if not self.enabled:
            return (
                torch.zeros(self.shape, dtype=torch.float32, device=device),
                torch.ones(self.shape, dtype=torch.float32, device=device),
            )
        return (
            torch.as_tensor(self.mean, dtype=torch.float32, device=device),
            torch.as_tensor(self.std, dtype=torch.float32, device=device),
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "shape": self.shape,
            "eps": self.eps,
            "clip": self.clip,
            "enabled": self.enabled,
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": self.count,
            "frozen": self.frozen,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.shape = tuple(state["shape"])
        self.eps = float(state["eps"])
        self.clip = float(state["clip"])
        self.enabled = bool(state["enabled"])
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])
        self.frozen = bool(state["frozen"])
