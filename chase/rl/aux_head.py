"""Delay-aware SAC, layer 3 (DA-2, plans/05 A3): a supervised forecast head on the actor's trunk.

Encoder sharing without touching :mod:`chase.rl.networks` / :mod:`chase.rl.sac`: the actor is the usual
``TanhGaussianActor`` whose ``net`` is ``[hidden layers..., output Linear]``; the **trunk** ``net[:-1]`` is the
shared encoder.  :class:`AuxForecastHead` maps trunk features to the green's displacement ``k`` ticks after the
newest snapshot, for ``k`` in ``horizons`` (default 1, 2, 4, 8), in units of ``v_ref`` (px per snapshot), the
same scale as the snapshot features.  The aux loss (Huber or MSE, ``weight``) is stepped by its own Adam over the
head (+ the trunk unless ``detach``); the SAC actor update is untouched, so with ``detach: true`` the head is a
pure probe of what the representation contains.  The actor's zero-initialised output layer means trunk
updates during the critic warm-start cannot move the policy, so the head trains from the first update.

Targets come from the twin's ground truth through the env's public state (no ``chase/envs`` change):
:class:`ForecastLabeler` samples ``(n_ticks_total, green_pos, path_id)`` of ``env.backend.twin`` every step into a
per-env ring, and the obs of step ``t`` is labelled once the ring covers ``snap_tick + max(horizons)``
(``env.snap_tick`` = global tick of the newest packet's snapshot, the same bookkeeping the reward aligner uses).
Because the snapshot is ~8 ticks stale, that is 1-2 steps later.  Ticks the 5.5 ms step clock skipped are
linearly interpolated from their neighbours; a horizon that crosses a path change (junction) is masked out (the
next path is a fresh random draw, not a forecasting target).  On the real app the same class would be fed by
the future *observed* snapshots instead (delayed self-supervision; not needed in the sim).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import nn

from chase.rl.networks import mlp

__all__ = ["AuxBuffer", "AuxConfig", "AuxForecastHead", "AuxTrainer", "ForecastLabeler"]


@dataclass
class AuxConfig:
    enabled: bool = False
    horizons: list[int] = field(default_factory=lambda: [1, 2, 4, 8])   # ticks after the newest snapshot
    weight: float = 0.1               # loss weight
    lr: float = 3e-4
    hidden: list[int] = field(default_factory=lambda: [128])            # head MLP (trunk features -> 2 * n_h)
    detach: bool = False              # True: the head does not shape the trunk (probe only)
    loss: str = "huber"               # huber | mse
    buffer_size: int = 100_000        # labelled (obs, target) pairs kept
    batch_size: int = 256
    aux_every: int = 1                # one aux step every k-th SAC update
    max_wait_steps: int = 16          # unlabelled obs are dropped after this many steps
    target_clip: float = 10.0         # |target| clipped (v_ref units)
    ring: int = 64                    # per-env twin tick samples kept

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> AuxConfig:
        d = dict(d or {})
        for k in ("horizons", "hidden"):
            if k in d:
                d[k] = [int(v) for v in d[k]]
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ================================================================================================ head
class AuxForecastHead(nn.Module):
    """``feats (n, F) -> (n, n_h, 2)`` forecast displacements."""

    def __init__(self, feat_dim: int, n_h: int, hidden=(128,), activation: str = "relu") -> None:
        super().__init__()
        self.n_h = int(n_h)
        self.net = mlp(int(feat_dim), tuple(int(h) for h in hidden), 2 * self.n_h, activation)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.net(feats).reshape(feats.shape[0], self.n_h, 2)


# ================================================================================================ buffer
class AuxBuffer:
    """Ring of labelled samples: ``obs (N, D)``, ``target (N, n_h, 2)``, ``mask (N, n_h)`` (1 = valid horizon)."""

    def __init__(self, capacity: int, obs_dim: int, n_h: int, seed: int | None = None) -> None:
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, int(obs_dim)), np.float32)
        self.target = np.zeros((self.capacity, int(n_h), 2), np.float32)
        self.mask = np.zeros((self.capacity, int(n_h)), np.float32)
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def add(self, obs: np.ndarray, target: np.ndarray, mask: np.ndarray) -> None:
        k = obs.shape[0]
        if k == 0:
            return
        idx = (self.ptr + np.arange(k)) % self.capacity
        self.obs[idx] = obs
        self.target[idx] = target
        self.mask[idx] = mask
        self.ptr = int((self.ptr + k) % self.capacity)
        self.size = int(min(self.size + k, self.capacity))

    def sample(self, batch_size: int, device="cpu") -> dict[str, torch.Tensor]:
        idx = self.rng.integers(0, self.size, size=batch_size)
        dev = torch.device(device)
        return {"obs": torch.as_tensor(self.obs[idx], device=dev), "target": torch.as_tensor(self.target[idx], device=dev),
                "mask": torch.as_tensor(self.mask[idx], device=dev)}


# ================================================================================================ labeller
class ForecastLabeler:
    """Ground-truth forecast targets from the twin, delivered when the target ticks have happened (module doc).

    ``observe(obs, env)`` is called with the obs the policy acts on, *before* ``env.step``; ready samples are
    pushed to ``buffer`` as ``(obs, target (n_h, 2), mask (n_h,))`` with ``target = (green(snap + k) - green_obs)
    / v_ref``.
    """

    def __init__(self, buffer: AuxBuffer, B: int, obs_dim: int, horizons, *, max_wait: int = 16, ring: int = 64,
                 target_clip: float = 10.0) -> None:
        self.buffer = buffer
        self.B, self.D = int(B), int(obs_dim)
        self.h = np.asarray(sorted(int(k) for k in horizons), np.int64)
        self.n_h = int(self.h.size)
        self.P, self.R = int(max_wait), int(ring)
        self.clip = float(target_clip)
        self.n_labelled = 0
        self.n_dropped = 0
        self.n_masked = 0
        self.reset()

    def reset(self) -> None:
        B, P, R = self.B, self.P, self.R
        self.ring_tick = np.full((B, R), -(10**9), np.int64)
        self.ring_pos = np.zeros((B, R, 2), np.float64)
        self.ring_pid = np.full((B, R), -1, np.int64)
        self.p_obs = np.zeros((B, P, self.D), np.float32)
        self.p_tick = np.zeros((B, P), np.int64)
        self.p_green = np.zeros((B, P, 2), np.float64)
        self.p_vref = np.ones((B, P), np.float64)
        self.p_valid = np.zeros((B, P), bool)

    @property
    def n_pending(self) -> int:
        return int(self.p_valid.sum())

    # --- twin samples -------------------------------------------------------------------------------------
    def push_twin(self, tick, pos, pid) -> None:
        self.ring_tick[:, 1:] = self.ring_tick[:, :-1]
        self.ring_pos[:, 1:] = self.ring_pos[:, :-1]
        self.ring_pid[:, 1:] = self.ring_pid[:, :-1]
        self.ring_tick[:, 0] = np.asarray(tick, np.int64).reshape(self.B)
        self.ring_pos[:, 0] = np.asarray(pos, np.float64).reshape(self.B, 2)
        self.ring_pid[:, 0] = np.asarray(pid, np.int64).reshape(self.B)

    def _lookup(self, b: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Green (n, 2), path id (n,) and validity (n,) at global tick ``tau[i]`` of env ``b[i]`` (interpolated)."""
        tk, tp, tpid = self.ring_tick[b], self.ring_pos[b], self.ring_pid[b]
        n = b.size
        ar = np.arange(n)
        le = tk <= tau[:, None]
        lo = le.argmax(axis=1)
        has_lo = le[ar, lo] & (tau <= tk[:, 0])
        t_lo = tk[ar, lo]
        exact = t_lo == tau
        hi = np.maximum(lo - 1, 0)
        t_hi = tk[ar, hi]
        w = np.where(exact, 0.0, (tau - t_lo) / np.maximum(t_hi - t_lo, 1))
        pos = tp[ar, lo] + w[:, None] * (tp[ar, hi] - tp[ar, lo])
        pid = tpid[ar, lo]
        same = exact | (tpid[ar, hi] == pid)
        return pos, pid, has_lo & same

    def observe(self, obs: np.ndarray, env) -> int:
        """Push the twin's sample, register ``obs`` and emit every sample whose horizons are covered."""
        tw = env.backend.twin
        self.push_twin(tw.n_ticks_total, tw.green_pos, tw.path_id)
        st = env.state
        # age the pending entries (drop the oldest slot) and register this step's obs at slot 0
        dropped = self.p_valid[:, -1].sum()
        self.n_dropped += int(dropped)
        self.p_obs[:, 1:] = self.p_obs[:, :-1]
        self.p_tick[:, 1:] = self.p_tick[:, :-1]
        self.p_green[:, 1:] = self.p_green[:, :-1]
        self.p_vref[:, 1:] = self.p_vref[:, :-1]
        self.p_valid[:, 1:] = self.p_valid[:, :-1]
        self.p_obs[:, 0] = np.asarray(obs, np.float32).reshape(self.B, self.D)
        self.p_tick[:, 0] = np.asarray(env.snap_tick, np.int64).reshape(self.B)
        self.p_green[:, 0] = np.asarray(st.green, np.float64).reshape(self.B, 2)
        self.p_vref[:, 0] = np.maximum(np.asarray(st.v_ref, np.float64).reshape(self.B), 1.0)
        self.p_valid[:, 0] = True
        return self._emit()

    def _emit(self) -> int:
        ready = self.p_valid & ((self.p_tick + int(self.h[-1])) <= self.ring_tick[:, :1])
        if not ready.any():
            return 0
        b, p = np.nonzero(ready)
        n = b.size
        snap = self.p_tick[b, p]
        pos_s, pid_s, ok_s = self._lookup(b, snap)
        tgt = np.zeros((n, self.n_h, 2), np.float32)
        mask = np.zeros((n, self.n_h), np.float32)
        green = self.p_green[b, p]
        vref = self.p_vref[b, p]
        # the app's uninitialised snapshot / twin green before the first tick is (0, 0): not a position
        ok_s &= (green > 0).any(axis=1) & (pos_s > 0).any(axis=1)
        for j, k in enumerate(self.h):
            pos, pid, ok = self._lookup(b, snap + int(k))
            valid = ok & ok_s & (pid == pid_s)
            tgt[:, j] = np.clip((pos - green) / vref[:, None], -self.clip, self.clip)
            mask[:, j] = valid
        self.p_valid[b, p] = False
        keep = mask.any(axis=1)
        self.n_masked += int(n - keep.sum())
        self.buffer.add(self.p_obs[b, p][keep], tgt[keep], mask[keep])
        self.n_labelled += int(keep.sum())
        return int(keep.sum())


# ================================================================================================ trainer piece
class AuxTrainer:
    """Owns the head, its optimiser, the labelled buffer and the labeller; plugs into ``ChaseTrainer``."""

    def __init__(self, cfg: AuxConfig, agent, obs_dim: int, n_envs: int, device="cpu", seed: int | None = None) -> None:
        self.cfg = cfg
        self.agent = agent
        self.device = torch.device(device)
        self.trunk: nn.Sequential = agent.actor.net[:-1]
        feat_dim = [m for m in self.trunk if isinstance(m, nn.Linear)][-1].out_features
        self.head = AuxForecastHead(feat_dim, len(cfg.horizons), cfg.hidden, agent.cfg.activation).to(self.device)
        params = list(self.head.parameters()) + ([] if cfg.detach else list(self.trunk.parameters()))
        self.opt = torch.optim.Adam(params, lr=cfg.lr)
        self.buffer = AuxBuffer(cfg.buffer_size, obs_dim, len(cfg.horizons), seed)
        self.labeler = ForecastLabeler(self.buffer, n_envs, obs_dim, cfg.horizons, max_wait=cfg.max_wait_steps,
                                       ring=cfg.ring, target_clip=cfg.target_clip)
        self.n_updates = 0
        self._sac_updates_seen = 0

    # --- data ---------------------------------------------------------------------------------------------
    def reset(self) -> None:
        self.labeler.reset()

    def observe(self, obs: np.ndarray, env) -> int:
        return self.labeler.observe(obs, env)

    # --- learning -----------------------------------------------------------------------------------------
    def features(self, obs_norm: torch.Tensor) -> torch.Tensor:
        if self.cfg.detach:
            with torch.no_grad():
                return self.trunk(obs_norm)
        return self.trunk(obs_norm)

    def forecast(self, obs_norm: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(obs_norm))

    def loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        pred = self.head(self.features(batch["obs"]))
        err = pred - batch["target"]
        if self.cfg.loss == "mse":
            per = (err * err).sum(-1)
        else:
            per = nn.functional.huber_loss(pred, batch["target"], reduction="none", delta=1.0).sum(-1)
        m = batch["mask"]
        loss = (per * m).sum() / m.sum().clamp_min(1.0)
        with torch.no_grad():
            se = (err * err).sum(-1)
            rmse = torch.sqrt((se * m).sum(0) / m.sum(0).clamp_min(1.0))
        stats = {"aux_loss": float(loss.item()), "aux_rmse_first": float(rmse[0].item()),
                 "aux_rmse_last": float(rmse[-1].item())}
        return loss, stats

    def update(self, norm_fn=None) -> dict[str, float]:
        """One aux step every ``aux_every`` SAC updates (call after each SAC update); ``norm_fn`` normalises obs."""
        self._sac_updates_seen += 1
        if self._sac_updates_seen % max(int(self.cfg.aux_every), 1) or len(self.buffer) < self.cfg.batch_size:
            return {}
        batch = self.buffer.sample(self.cfg.batch_size, self.device)
        if norm_fn is not None:
            batch["obs"] = norm_fn(batch["obs"])
        loss, stats = self.loss(batch)
        self.opt.zero_grad(set_to_none=True)
        (self.cfg.weight * loss).backward()
        self.opt.step()
        self.n_updates += 1
        stats["aux_buffer"] = float(len(self.buffer))
        stats["aux_pending"] = float(self.labeler.n_pending)
        return stats

    # --- persistence --------------------------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {"head": self.head.state_dict(), "opt": self.opt.state_dict(), "n_updates": self.n_updates,
                "horizons": list(self.cfg.horizons)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.head.load_state_dict(state["head"])
        self.opt.load_state_dict(state["opt"])
        self.n_updates = int(state.get("n_updates", 0))
