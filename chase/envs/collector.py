"""Transition collectors that bridge ``ChaseEnv.step`` and a replay buffer (design item 5c).

The buffer is duck-typed: ``buffer.add(obs, act, rew, next_obs, done)`` with a leading batch dimension.
``chase.rl.replay.ReplayBuffer`` requires that dimension to equal its ``n_envs`` and keeps per-stream
n-step windows, so the default (``batched=True``) emits one transition per env at a time — each env's
transitions stay in step order, so n-step windows remain valid.  ``batched=False`` pushes every finalised
transition on its own with a leading dimension of 1 (for buffers without stream bookkeeping).

* :class:`AlignedCollector` — holds ``(obs, act, next_obs)`` per ``step_id`` until the aligned reward for
  that step arrives in ``info["aligned"]`` (``reward_mode: aligned``).
* :class:`ProxyCollector` — pushes immediately with the proxy reward (``reward_mode: proxy``; the n-step
  ablation lives in the buffer's ``n_step``).

``done`` is always 0: paths run on continuously (continuing task), path ends are truncations.
"""
from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

__all__ = ["AlignedCollector", "ProxyCollector", "collect", "make_collector"]


class AlignedCollector:
    def __init__(self, buffer: Any, n_envs: int, *, batched: bool = True) -> None:
        self.buffer = buffer
        self.B = int(n_envs)
        self.batched = batched
        self.pending: list[dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] = [{} for _ in range(self.B)]
        self.ready: list[deque[tuple[np.ndarray, np.ndarray, float, np.ndarray]]] = [deque() for _ in range(self.B)]
        self.n_pushed = 0
        self.n_missing = 0  # aligned rewards for step ids never registered (should stay 0)

    def on_step(self, obs, act, next_obs, info: dict[str, Any]) -> int:
        """Register this step's transitions and push whatever became final.  Returns transitions pushed."""
        obs = np.asarray(obs, np.float32)
        act = np.asarray(act, np.float32)
        next_obs = np.asarray(next_obs, np.float32)
        ids = np.asarray(info["step_id"], np.int64)
        for b in range(self.B):
            self.pending[b][int(ids[b])] = (obs[b].copy(), act[b].copy(), next_obs[b].copy())
        for b, step, r, _n in info.get("aligned", ()):
            tr = self.pending[b].pop(int(step), None)
            if tr is None:
                self.n_missing += 1
                continue
            self.ready[b].append((tr[0], tr[1], float(r), tr[2]))
        return self._push()

    def _push(self) -> int:
        pushed = 0
        if self.batched:
            while all(self.ready):
                rows = [q.popleft() for q in self.ready]
                self.buffer.add(
                    np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]),
                    np.asarray([r[2] for r in rows], np.float32), np.stack([r[3] for r in rows]),
                    np.zeros(self.B, np.float32),
                )
                pushed += self.B
        else:
            for q in self.ready:
                while q:
                    o, a, r, n = q.popleft()
                    self.buffer.add(o[None], a[None], np.asarray([r], np.float32), n[None], np.zeros(1, np.float32))
                    pushed += 1
        self.n_pushed += pushed
        return pushed

    @property
    def n_pending(self) -> int:
        return sum(len(p) for p in self.pending)

    @property
    def n_ready(self) -> int:
        return sum(len(q) for q in self.ready)


class ProxyCollector:
    def __init__(self, buffer: Any, n_envs: int) -> None:
        self.buffer = buffer
        self.B = int(n_envs)
        self.n_pushed = 0

    def on_step(self, obs, act, next_obs, info: dict[str, Any], reward=None) -> int:
        rew = np.asarray(info["proxy_reward"] if reward is None else reward, np.float32).reshape(-1)
        self.buffer.add(np.asarray(obs, np.float32), np.asarray(act, np.float32), rew,
                        np.asarray(next_obs, np.float32), np.zeros(self.B, np.float32))
        self.n_pushed += self.B
        return self.B


def make_collector(reward_mode: str, buffer: Any, n_envs: int, **kw) -> AlignedCollector | ProxyCollector:
    if reward_mode == "aligned":
        return AlignedCollector(buffer, n_envs, **kw)
    if reward_mode == "proxy":
        return ProxyCollector(buffer, n_envs)
    raise ValueError(f"reward_mode must be 'aligned' or 'proxy', got {reward_mode!r}")


def collect(env, policy, collector, n_steps: int, obs=None) -> np.ndarray:
    """Roll ``policy`` in ``env`` for ``n_steps`` batched steps feeding ``collector``; returns the last obs."""
    if obs is None:
        obs, _ = env.reset()
    for _ in range(n_steps):
        a = policy.act(obs, env)
        next_obs, r, _term, _trunc, info = env.step(a)
        if isinstance(collector, ProxyCollector):
            collector.on_step(obs, a, next_obs, info, reward=r)
        else:
            collector.on_step(obs, a, next_obs, info)
        obs = next_obs
    return obs
