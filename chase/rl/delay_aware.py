"""Delay-aware SAC, layer 1 (DA-1a, plans/05 A3): explicit delay state in the policy input.

The base observation (``chase/envs/obs.py``) already carries the ages of the last ``M = 6`` commands
(``cmd{j}_age``, units of 100 ms) and three timing scalars (snapshot age, inter-snapshot and packet intervals).
What it lacks is the *send -> apply delay* and how it lines up with the snapshot's staleness.  This module adds a
small feature block, selectable with ``env.delay_features`` in the YAML:

* ``da_d_hat_ticks`` / ``da_d_sigma_ticks``: the delay estimate and its spread in UI ticks.  Residual mode reads
  the base controller's :class:`chase.classical.delay.DelayEstimator` (``d_hat_ms`` / ``d_sigma_ms``: the robust
  interval intersection of the blue-echo matches); pure mode has no base, so the block runs its **own** estimator
  per env (``dither=False``: it cannot alter the commands) from the same packet / command hooks.
* ``da_d_consistent`` (1 = the interval intersection is consistent, 0 = median/MAD fallback), ``da_inflight``
  (commands sent after the one the blue currently shows).
* ``da_snap_age_ticks``: age of the newest snapshot's *position* at the send instant, ``(t_send - t_snap) + R + T/2``
  in ticks (the snapshot is drawn ``R + T/2`` before its value first reaches the client; ``R`` = the base's
  ``refresh_ms_hat`` or the obs builder's ``isi_ms``).
* ``da_apply_offset_ticks``: the **expected apply tick offset** ``(snapshot age + d_hat) / T``, i.e. how many ticks
  ahead of the newest snapshot the command sent now will take effect.
* optional ``cmd_ages: true``: the last ``M`` command ages again, in ticks (they are already in the base obs; this
  only rescales them, off by default).

``T`` is the UI tick period the client assumes (``tick_ms``; ``null`` = the env's ``nominal_tick_ms``, 5.5 ms).
Everything is client-side information; no ground truth is read.

Layer 2 (DA-1b, credit alignment) needs no code: ``env.reward_mode: proxy`` + ``train.n_step: n`` runs the
:class:`chase.envs.collector.ProxyCollector` into :class:`chase.rl.replay.ReplayBuffer` with n-step returns
(``configs/sac_residual_nstep.yaml``; :func:`nstep_targets` is the hand-check used by the tests).  Layer 3 (the
auxiliary forecast head) is :mod:`chase.rl.aux_head`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from chase.classical.delay import DelayEstimator
from chase.envs.obs import EnvState
from chase.rl.features import ExtraFeatures, FeatureConfig

__all__ = ["CombinedFeatures", "DelayFeatureConfig", "DelayFeatures", "build_features", "nstep_targets"]

US_PER_MS = 1000.0
_BANK_KEYS = ("d_hat_ms", "d_sigma_ms", "d_consistent", "inflight", "refresh_ms_hat")


@dataclass
class DelayFeatureConfig:
    enabled: bool = True
    tick_ms: float | None = None      # UI tick period T the client assumes (None = env.cfg.nominal_tick_ms)
    cmd_ages: bool = False            # ages of the last M commands in ticks (already in the base obs in 100 ms)
    clip_ticks: float = 50.0          # d_hat / spread / ages clipped at this many ticks
    prior_ms: float = 3.0             # own estimator (no bank): prior delay until the first echo match
    prior_sigma_ms: float = 2.0

    @classmethod
    def from_dict(cls, d: dict[str, Any] | bool | None) -> DelayFeatureConfig:
        if d is None or d is False:
            return cls(enabled=False)
        if d is True:
            return cls()
        return cls(**{k: v for k, v in dict(d).items() if k in cls.__dataclass_fields__})


class DelayFeatures:
    """``(B, dim)`` delay block for :class:`chase.envs.chase_env.ChaseEnv` (module doc).  ``attach(env)`` before
    ``env.reset``: hooks ``obs_builder.on_packet`` / ``on_command`` / ``reset`` on the instance (after any
    :class:`ExtraFeatures` hook) and picks the source of d-hat (the env's controller bank, else its own
    estimators)."""

    NAMES = ("da_d_hat_ticks", "da_d_sigma_ticks", "da_d_consistent", "da_inflight", "da_snap_age_ticks",
             "da_apply_offset_ticks")

    def __init__(self, B: int, cfg: DelayFeatureConfig | dict | bool | None = None, *, M: int = 6) -> None:
        self.B = int(B)
        self.cfg = cfg if isinstance(cfg, DelayFeatureConfig) else DelayFeatureConfig.from_dict(cfg)
        self.env = None
        self.bank = None
        self.own: list[DelayEstimator] | None = None
        self.M = int(M)  # the obs builder's command history length (checked at attach)
        self.tick_ms = float(self.cfg.tick_ms) if self.cfg.tick_ms else 5.5

    @property
    def dim(self) -> int:
        return len(self.NAMES) + (self.M if self.cfg.cmd_ages else 0)

    def feature_names(self) -> list[str]:
        names = list(self.NAMES)
        if self.cfg.cmd_ages:
            names += [f"da_cmd{j}_age_ticks" for j in range(self.M)]
        return names

    # ------------------------------------------------------------------------------------------ hooks
    def attach(self, env) -> DelayFeatures:
        ob = env.obs_builder
        if getattr(ob, "_delay_features_hooked", False):
            raise RuntimeError("DelayFeatures.attach: this env is already hooked")
        self.env = env
        self.bank = getattr(env, "bank", None)
        if int(ob.M) != self.M:
            raise ValueError(f"DelayFeatures built for M={self.M} commands but the obs builder has M={ob.M}")
        if self.cfg.tick_ms is None:
            self.tick_ms = float(getattr(getattr(env, "cfg", None), "nominal_tick_ms", 5.5))
        if self.bank is None:
            self.own = [DelayEstimator(prior_ms=self.cfg.prior_ms, prior_sigma_ms=self.cfg.prior_sigma_ms,
                                       dither=False, obs_mode="abs_diff") for _ in range(self.B)]
            feat = self
            orig_on_packet, orig_on_command, orig_reset = ob.on_packet, ob.on_command, ob.reset

            def on_packet(t, gx, gy, f8, f9, ex, ey, mask=None):
                orig_on_packet(t, gx, gy, f8, f9, ex, ey, mask=mask)
                feat._own_observe(t, gx, gy, f8, f9, mask)

            def on_command(t_send, xy, mask=None):
                orig_on_command(t_send, xy, mask=mask)
                feat._own_command(t_send, xy, mask)

            def reset():
                orig_reset()
                for d in feat.own:
                    d.reset()

            ob.on_packet, ob.on_command, ob.reset = on_packet, on_command, reset
        ob._delay_features_hooked = True
        return self

    def _own_observe(self, t, gx, gy, f8, f9, mask) -> None:
        assert self.own is not None and self.env is not None
        e = np.arange(self.B) if mask is None else np.flatnonzero(np.asarray(mask, bool))
        if e.size == 0:
            return
        diff = self.env.obs_builder.abs_diff(gx, gy, f8, f9, mask)   # |g - b| regardless of the wire semantics
        t = np.asarray(t, np.int64).reshape(-1)
        gx = np.asarray(gx).reshape(-1)
        gy = np.asarray(gy).reshape(-1)
        for b in e:
            self.own[b].observe(t[b] / US_PER_MS, int(gx[b]), int(gy[b]), int(diff[b, 0]), int(diff[b, 1]))

    def _own_command(self, t_send, xy, mask=None) -> None:
        assert self.own is not None
        t_send = np.asarray(t_send, np.int64).reshape(-1)
        xy = np.asarray(xy).reshape(self.B, 2)
        for b in (range(self.B) if mask is None else np.flatnonzero(np.asarray(mask, bool)).tolist()):
            self.own[b].record_command(t_send[b] / US_PER_MS, int(xy[b, 0]), int(xy[b, 1]))

    # ------------------------------------------------------------------------------------------ output
    def _delay_stats(self, st: EnvState) -> np.ndarray:
        """(B, 5): d_hat_ms, d_sigma_ms, consistent, inflight, refresh_ms."""
        out = np.zeros((self.B, 5))
        if self.bank is not None:
            out[:] = self.bank.diagnostics(list(_BANK_KEYS))
            bad = out[:, 4] <= 0
            out[bad, 4] = st.isi_ms[bad]
        elif self.own is not None:
            for b, d in enumerate(self.own):
                out[b, :4] = (d.d_hat_ms, d.d_sigma_ms, float(d.consistent), d.inflight)
            out[:, 4] = st.isi_ms
        else:
            out[:, 0], out[:, 1], out[:, 4] = self.cfg.prior_ms, self.cfg.prior_sigma_ms, st.isi_ms
        return out

    def __call__(self, st: EnvState) -> np.ndarray:
        assert self.env is not None, "DelayFeatures.attach(env) first"
        T = self.tick_ms
        c = float(self.cfg.clip_ticks)
        s = self._delay_stats(st)
        d_hat, d_sig, cons, infl, R = s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4]
        ob = self.env.obs_builder
        t_send = np.asarray(st.t_send, np.int64)
        snap_age_ms = (t_send - ob.snap_t[:, 0]) / US_PER_MS + R + 0.5 * T
        snap_age = np.clip(snap_age_ms / T, 0.0, c)
        parts = [np.clip(d_hat / T, 0.0, c), np.clip(d_sig / T, 0.0, c), cons, np.clip(infl, 0.0, c),
                 snap_age, np.clip((snap_age_ms + d_hat) / T, 0.0, 2 * c)]
        out = np.stack(parts, axis=1)
        if self.cfg.cmd_ages:
            has = (ob.n_cmd > 0)[:, None]
            ages = np.where(has, (st.t_now[:, None] - ob.cmd_t) / US_PER_MS / T, 0.0)
            out = np.concatenate([out, np.clip(ages, 0.0, c)], axis=1)
        return out


class CombinedFeatures:
    """``ExtraFeatures`` + ``DelayFeatures`` as one ``extra_features`` hook; attribute access falls through to the
    :class:`ExtraFeatures` block so ``env.features.n_packets`` etc. keep working."""

    def __init__(self, base: ExtraFeatures, delay: DelayFeatures) -> None:
        self.base = base
        self.delay = delay
        self.B = base.B

    @property
    def dim(self) -> int:
        return self.base.dim + self.delay.dim

    def feature_names(self) -> list[str]:
        return self.base.feature_names() + self.delay.feature_names()

    def attach(self, env) -> CombinedFeatures:
        self.base.attach(env)
        self.delay.attach(env)
        return self

    def __call__(self, st: EnvState) -> np.ndarray:
        return np.concatenate([np.asarray(self.base(st), np.float64).reshape(self.B, -1),
                               np.asarray(self.delay(st), np.float64).reshape(self.B, -1)], axis=1)

    def __getattr__(self, name: str):
        return getattr(self.base, name)


def build_features(B: int, features: dict[str, Any] | None, delay_features: dict[str, Any] | bool | None,
                   *, M: int = 6):
    """The env's ``extra_features`` object: the plain :class:`ExtraFeatures` unless ``delay_features`` is on
    (``M`` = the env's command history length, ``EnvConfig.M``)."""
    base = ExtraFeatures(B, FeatureConfig.from_dict(features))
    dcfg = DelayFeatureConfig.from_dict(delay_features)
    if not dcfg.enabled:
        return base
    return CombinedFeatures(base, DelayFeatures(B, dcfg, M=M))


def nstep_targets(rewards: np.ndarray, n: int, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """Hand-check of the replay's n-step return for one continuing stream: for every t with a full window,
    ``sum_k gamma^k r[t+k]`` (k < n) and the bootstrap discount ``gamma^n``.  ``rewards`` (T,) in step order."""
    r = np.asarray(rewards, np.float64).reshape(-1)
    T = r.size - n + 1
    if T <= 0:
        return np.zeros(0), np.zeros(0)
    w = gamma ** np.arange(n)
    ret = np.array([float((r[t:t + n] * w).sum()) for t in range(T)])
    return ret, np.full(T, gamma ** n)
