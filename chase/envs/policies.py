"""Simple policies for validating the env (design item 7).  All share ``act(obs_batch, env) -> action``.

* ``EchoPolicy``   a = 0: in pure mode the command is the stale snapshot green + (Sg - 20).
* ``HoldPolicy``   re-send the previous command (gate = -1 in gate mode; inverted through base/scale otherwise).
* ``RandomPolicy`` uniform in [-1, 1].
* ``OraclePolicy`` reads the twin's ground truth: the tick at which this command will first be scored and the
  green the UI loop will show then (``oracle_base``).  Exact through ``action_mode="residual"`` with
  ``base_fn=oracle_base`` (a = 0); in other modes the action is inverted through base/scale and may saturate.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from chase.envs.obs import EnvState

__all__ = ["EchoPolicy", "HoldPolicy", "OraclePolicy", "Policy", "RandomPolicy", "make_policy", "oracle_base"]


class Policy(Protocol):
    def act(self, obs: np.ndarray, env) -> np.ndarray: ...


def _with_gate(a: np.ndarray, env, gate: float) -> np.ndarray:
    if env.act_dim == 3:
        a = np.concatenate([a, np.full((a.shape[0], 1), gate, np.float32)], axis=1)
    return a.astype(np.float32)


def _invert(target: np.ndarray, env) -> np.ndarray:
    base, scale = env.base_scale()
    a = (np.asarray(target, np.float64) - base) / np.maximum(scale, 1e-9)[:, None]
    return np.clip(a, -1.0, 1.0)


class EchoPolicy:
    def act(self, obs, env) -> np.ndarray:
        return _with_gate(np.zeros((env.num_envs, 2), np.float32), env, 1.0)


class HoldPolicy:
    def act(self, obs, env) -> np.ndarray:
        st = env.state
        if env.act_dim == 3:
            return _with_gate(np.zeros((env.num_envs, 2), np.float32), env, -1.0)
        a = _invert(st.prev_cmd, env)
        return np.where(st.has_cmd[:, None], a, 0.0).astype(np.float32)


class RandomPolicy:
    def __init__(self, seed: int | None = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, size=(env.num_envs, env.act_dim)).astype(np.float32)


def oracle_base(st: EnvState) -> np.ndarray:
    """Blue top-left that is exactly on target at the first UI tick scored after this command is applied.

    Ground truth from the twin: the command sent at ``t_send`` arrives after the median network delay and is
    applied when the RX loop is free (``max(t_rx_free, t_arrival)``); a tick at exactly the apply time is
    scored before the command (UI < RX tie rule), so the first scored tick is the first one strictly after
    it.  ``VecTwin.green_at`` extrapolates from the scheduled next tick with the nominal period and holds the
    last point beyond the path end (the next random path is unknown even to the oracle).
    """
    tw = st.backend.twin
    t_arr = st.t_send + st.backend.net_median_us()
    t_apply = np.maximum(tw.t_rx_free, t_arr)
    period = st.backend.ui_period_us()
    t_query = np.maximum(t_apply + period, tw.t_ui)
    return tw.oracle_target(t_query)


class OraclePolicy:
    def act(self, obs, env) -> np.ndarray:
        target = oracle_base(env.state)
        return _with_gate(_invert(target, env), env, 1.0)


def make_policy(name: str, seed: int = 0) -> Policy:
    if name == "echo":
        return EchoPolicy()
    if name == "hold":
        return HoldPolicy()
    if name == "random":
        return RandomPolicy(seed)
    if name == "oracle":
        return OraclePolicy()
    raise ValueError(f"unknown policy {name!r}")
