"""ChaseEnv: batched Gymnasium-style environment over the digital twin (design items 1, 2, 4, 6).

Step semantics
    one env step = one packet received by the client (~150 Hz).  The policy's action becomes exactly one 'P'
    command sent at ``t_send = t_arrival + client_compute`` (drawn from the twin's timing profile; no sleeps),
    then the env advances to the next packet.  Paths run continuously (the app's Testing mode): the env never
    resets mid-stream; ``truncated`` is True on the first step after a path boundary (episode bookkeeping),
    ``terminated`` is always False, ``done_bootstrap`` for SAC is always False.  ``reset(seed)`` rebuilds the
    twin, sends the 'C' (speed, size) the client would send on connect and returns the first observation.

Action (``action_mode``)
    a in [-1, 1]^2 (^3 for ``gate``); ``cmd = round(base + a * scale)`` clipped to the inset box.
    pure:     base = newest snapshot green + (Sg - 20), scale = max_delay_ticks * v_tick + 2T with
              v_tick = v_ref / (inter-snapshot interval / nominal_tick_ms)  (the client cannot know the true
              tick period; 5.5 ms is the SPEC nominal — a classical T-hat estimate can replace it later);
    residual: base = base_fn(state) (default: the pure base), scale = 2T;
    gate:     third component g: g < 0 re-sends the previous command (still sends: SPEC section 4 idle rule).

Reward
    ``step`` returns the immediate proxy (current packet flags + |diff|, see ``reward.proxy_reward``); the
    credit-aligned rewards arrive in ``info["aligned"]`` as ``(env, step_id, reward, n_ticks)`` tuples,
    ``n_ticks == 0`` meaning "never active" (see ``reward.RewardAligner``).  ``info["step_id"]`` holds the
    id of the command sent in this step, per env.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from chase.envs.backends.sim import SimBackend
from chase.envs.obs import EnvState, ObsBuilder
from chase.envs.reward import PathStats, RewardAligner, proxy_reward
from chase.sim import bounds
from chase.sim.core import load_spec, spec_values
from chase.sim.timing import load_profiles

__all__ = ["ACTION_MODES", "ChaseEnv", "EnvConfig", "load_env_config"]

ACTION_MODES = ("pure", "residual", "gate")
REWARD_MODES = ("aligned", "proxy")
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "env_default.yaml"


@dataclass
class EnvConfig:
    n_envs: int = 32
    profile: str = "nominal"
    speed: Any = 200
    size: Any = 50
    mode: str = "testing"
    seeds_file: str | None = None
    K: int = 8
    M: int = 6
    lam: float = 0.1
    action_mode: str = "pure"
    reward_mode: str = "aligned"
    window: int = 16
    flag_window: int = 10
    max_delay_ticks: float = 14.0
    nominal_tick_ms: float = 5.5
    min_isi_ms: float = 28.0
    jump_factor: float = 4.0
    turn_cos: float = 0.5
    spec_path: str = "configs/spec.yaml"
    profiles_path: str = "configs/sim_profiles.yaml"
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EnvConfig:
        d = dict(d.get("env", d))
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def load_env_config(path: str | Path | None = None, **overrides) -> EnvConfig:
    """``configs/env_default.yaml`` (+ optional override YAML) + keyword overrides -> EnvConfig."""
    with open(DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f) or {}
    if path is not None:
        with open(path) as f:
            over = yaml.safe_load(f) or {}
        cfg["env"] = {**cfg.get("env", {}), **over.get("env", over)}
    cfg["env"] = {**cfg.get("env", {}), **overrides}
    return EnvConfig.from_dict(cfg)


class ChaseEnv:
    """Batched env (``num_envs`` streams) with the ``BatchedEnv`` surface used by ``chase.rl.trainer``."""

    def __init__(
        self,
        cfg: EnvConfig | dict | None = None,
        *,
        base_fn: Callable[[EnvState], np.ndarray] | None = None,
        extra_features: Callable[[EnvState], np.ndarray] | None = None,
        extra_dim: int = 0,
        spec_dict: dict | None = None,
        profile_dict: dict | None = None,
        **overrides,
    ) -> None:
        if cfg is None:
            cfg = load_env_config(**overrides)
        elif isinstance(cfg, dict):
            cfg = EnvConfig.from_dict({**cfg.get("env", cfg), **overrides})
        elif overrides:
            cfg = EnvConfig(**{**cfg.__dict__, **overrides})
        if cfg.action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode must be one of {ACTION_MODES}, got {cfg.action_mode!r}")
        if cfg.reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}, got {cfg.reward_mode!r}")
        self.cfg = cfg
        self.num_envs = self.B = int(cfg.n_envs)
        self.spec = spec_dict if spec_dict is not None else load_spec(cfg.spec_path)
        self.profile = profile_dict if profile_dict is not None else load_profiles(cfg.profiles_path)[cfg.profile]
        self.scoring = spec_values(self.spec["scoring"])
        geom = spec_values(self.spec["geometry"])
        self.sb = int(geom["blue_size"])
        self.inset = int(geom["clamp_margin"])
        self.box_lo = np.array([self.inset, self.inset], np.int64)
        self.box_hi = np.array([int(geom["pane_w"]) - self.inset, int(geom["pane_h"]) - self.inset], np.int64)
        self.action_mode = cfg.action_mode
        self.reward_mode = cfg.reward_mode
        self.base_fn = base_fn
        self.act_dim = 3 if cfg.action_mode == "gate" else 2
        self.backend = SimBackend(self.B, self.spec, self.profile, mode=cfg.mode, seeds_file=cfg.seeds_file)
        self.obs_builder = ObsBuilder(self.B, cfg.K, cfg.M, window=cfg.window, flag_window=cfg.flag_window,
                                      extra_features=extra_features, extra_dim=extra_dim, inset=self.inset,
                                      min_isi_ms=cfg.min_isi_ms, jump_factor=cfg.jump_factor, turn_cos=cfg.turn_cos)
        self.obs_dim = self.obs_builder.obs_dim
        self.rng = np.random.default_rng(0)
        self.speed = np.full(self.B, 200, np.int32)
        self.size = np.full(self.B, 50.0)
        self.sg = np.zeros(self.B, np.int32)
        self.two_t = np.ones(self.B)
        self.step_id = np.zeros(self.B, np.int64)
        self.prev_path_id = np.zeros(self.B, np.int64)
        self.t_send_next = np.zeros(self.B, np.int64)
        self.snap_tick = np.zeros(self.B, np.int64)
        self.last_cmd = np.zeros((self.B, 2), np.int32)
        self.last_base = np.zeros((self.B, 2))
        self.last_scale = np.zeros(self.B)
        self.state: EnvState | None = None
        self.aligner: RewardAligner | None = None
        self.path_stats: PathStats | None = None
        self.seed: int | None = None

    # ------------------------------------------------------------------------------------------ helpers
    def _choose(self, v, n: int, dtype):
        v = np.asarray(v)
        if v.ndim == 0:
            return np.full(n, v, dtype)
        if v.shape[0] == n and v.ndim == 1 and not isinstance(self.cfg.speed, list):
            return v.astype(dtype)
        return self.rng.choice(v.reshape(-1), size=n).astype(dtype)

    def _config_tolerance(self) -> None:
        self.sg = np.asarray(bounds.green_size(self.size), np.int32).reshape(self.B)
        self.two_t = 2.0 * np.asarray(bounds.tolerance(self.speed.astype(np.float64), self.size, self.scoring),
                                      np.float64).reshape(self.B)

    def _ingest(self, pkt) -> None:
        self.obs_builder.on_packet(pkt.t_us, pkt.gx, pkt.gy, pkt.f8, pkt.f9, pkt.ex, pkt.ey)
        self.snap_tick = self.backend.last_pkt_snap_tick.copy()
        self.t_send_next = pkt.t_us + self.backend.client_delay_us()
        self.state = self.obs_builder.state(self.t_send_next, self.sg, self.two_t, self.speed, self.size,
                                            backend=self.backend)

    def _obs(self) -> np.ndarray:
        assert self.state is not None
        return self.obs_builder.build(self.state)

    # ------------------------------------------------------------------------------------------ action
    def base_scale(self) -> tuple[np.ndarray, np.ndarray]:
        """(base (B, 2) float64, scale (B,) float64) for the current state (pure function of the state)."""
        st = self.state
        assert st is not None
        pure_base = st.green.astype(np.float64) + (st.sg - self.sb)[:, None]
        if self.action_mode == "residual" and self.base_fn is not None:
            base = np.asarray(self.base_fn(st), np.float64).reshape(self.B, 2)
        else:
            base = pure_base
        if self.action_mode == "residual":
            scale = st.two_t.copy()
        else:
            v_tick = st.v_ref / np.maximum(st.isi_ms / self.cfg.nominal_tick_ms, 1e-3)
            scale = self.cfg.max_delay_ticks * v_tick + st.two_t
        return base, scale

    def command_from_action(self, action) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """-> (cmd int32 (B, 2), base, scale, gated bool (B,))."""
        a = np.clip(np.asarray(action, np.float64).reshape(self.B, self.act_dim), -1.0, 1.0)
        base, scale = self.base_scale()
        cmd = np.rint(base + a[:, :2] * scale[:, None]).astype(np.int64)
        cmd = np.clip(cmd, self.box_lo, self.box_hi).astype(np.int32)
        gated = np.zeros(self.B, bool)
        if self.action_mode == "gate":
            st = self.state
            assert st is not None
            gated = (a[:, 2] < 0.0) & st.has_cmd
            cmd = np.where(gated[:, None], st.prev_cmd, cmd).astype(np.int32)
        return cmd, base, scale, gated

    # ------------------------------------------------------------------------------------------ API
    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.seed = int(seed)
        elif self.seed is None:
            self.seed = 0
        else:
            self.seed += 1  # a fresh twin on every reset, still reproducible from the first seed
        self.rng = np.random.default_rng(self.seed)
        cfg = self.cfg
        self.speed = self._choose(cfg.speed, self.B, np.int32)
        self.size = self._choose(cfg.size, self.B, np.float64)
        self._config_tolerance()
        twin = self.backend.reset(int(self.rng.integers(0, 2**31)), self.speed, self.size)
        self.obs_builder.reset()
        self.aligner = RewardAligner(self.B, cfg.lam, self.two_t)
        self.path_stats = PathStats(self.B)
        self.step_id[:] = 0
        self.last_cmd[:] = 0
        # the client's 'C' on connect (the twin is already configured; this mirrors the wire traffic)
        self.backend.send_config(self.speed, self.size, twin.t_now + self.backend.client_delay_us())
        pkt = self.backend.next_packet()
        ticks, applies = self.backend.drain()  # ticks before the first packet still count for the path stats
        self.aligner.update(ticks, applies)
        self.path_stats.update(ticks)
        self._ingest(pkt)
        self.prev_path_id = twin.path_id.copy()
        obs = self._obs()
        return obs, self._info(np.zeros(self.B, bool), [], [], np.zeros(self.B, np.float32), np.zeros(self.B, bool))

    def step(self, action) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        assert self.aligner is not None and self.path_stats is not None, "call reset() first"
        cmd, base, scale, gated = self.command_from_action(action)
        t_send = self.t_send_next
        seq = self.backend.send_position(cmd[:, 0], cmd[:, 1], t_send)
        ids = self.step_id.copy()
        self.aligner.register(seq, ids, self.snap_tick)
        self.obs_builder.on_command(t_send, cmd)
        self.last_cmd, self.last_base, self.last_scale = cmd, base, scale
        pkt = self.backend.next_packet()
        ticks, applies = self.backend.drain()
        aligned = self.aligner.update(ticks, applies)
        path_done = self.path_stats.update(ticks)
        self._ingest(pkt)
        st = self.state
        assert st is not None
        r = proxy_reward(st.ex, st.ey, st.diff, st.sg, self.sb, st.two_t, self.cfg.lam)
        twin = self.backend.twin
        assert twin is not None
        trunc = twin.path_id != self.prev_path_id
        self.prev_path_id = twin.path_id.copy()
        term = np.zeros(self.B, bool)
        obs = self._obs()
        info = self._info(trunc, aligned, path_done, r, gated, ids)
        self.step_id += 1
        return obs, r, term, trunc, info

    def _info(self, trunc, aligned, path_done, r, gated, ids=None) -> dict[str, Any]:
        twin = self.backend.twin
        assert twin is not None and self.aligner is not None
        return {
            "step_id": self.step_id.copy() if ids is None else ids,
            "aligned": aligned,
            "path_done": path_done,           # (env, path_id, error_pct, n_ticks) for paths that just ended
            "proxy_reward": r,
            "error_pct": twin.error_pct(),
            "path_id": twin.path_id.copy(),
            "junction": trunc,                # path boundary crossed since the previous step (ground truth)
            "junction_detected": self.obs_builder.junction_detected.copy(),
            "d_true_ticks": self.aligner.last_d_true.copy(),
            "n": twin.n.copy(),
            "speed": self.speed.copy(),
            "size": self.size.copy(),
            "ticks_elapsed": twin.ticks.copy(),
            "cmd": self.last_cmd.copy(),
            "base": self.last_base.copy(),
            "scale": self.last_scale.copy(),
            "gated": gated,
            "v_ref": self.obs_builder.v_ref.copy(),
            "obs_mode_blue": self.obs_builder.mode_blue.copy(),
        }

    def close(self) -> None:
        return None
