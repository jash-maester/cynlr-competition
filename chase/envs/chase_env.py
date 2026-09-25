"""ChaseEnv: batched Gymnasium-style environment over the digital twin (design items 1, 2, 4, 6).

Step semantics (``command_clock_ms``)
    packet-driven (``None``, default): one env step = one packet received by the client (~150 Hz).  The
    policy's action becomes exactly one 'P' sent at ``t_send = t_arrival + client_compute`` (drawn from the
    twin's timing profile; no sleeps), then the env advances to the next packet.
    command clock (a period in ms): one env step = one command slot on the client's own clock,
    ``t_k = t_0 + k * period`` (+ optional Gaussian jitter ``command_clock_jitter_ms``, non-accumulating),
    ``t_0`` = arrival of the first packet after connect.  ``step(a)`` sends exactly one 'P' at
    ``t_k + client_compute``, then moves the client to ``t_{k+1}``: the twin advances to that instant and
    every packet that arrived at or before it is ingested in arrival order (0, 1 or 2 per env), so the
    returned observation reflects the newest packet and the time since it (``t_now`` = the slot).
    Paths run continuously (the app's Testing mode): the env never resets mid-stream; ``truncated`` is True
    on the first step after a path boundary (episode bookkeeping), ``terminated`` is always False,
    ``done_bootstrap`` for SAC is always False.  ``reset(seed)`` rebuilds the twin, sends the 'C' (speed,
    size) the client would send on connect and returns the first observation.

In-flight guard (``inflight_guard``; default ON whenever ``command_clock_ms`` is set, OFF packet-driven)
    The deployed client never sends blindly: ``chase.classical.eval_grid.AckGuard`` (the same object the classical
    grid and ``scripts/run_live.py`` use) counts commands not yet acknowledged by a packet (bytes 8-15 read with
    the per-env semantics of the obs builder's vote, a switch resets the guard as in ``run_live``) and enforces a
    ``min_send_ms`` rate floor and a 20 ms idle cap.  One guard per env; at every observation instant
    ``may_send(t_send, inflight=own)`` decides whether the coming step's 'P' goes out (``own`` = in controller mode
    the controller's own ``delay.inflight`` when it has one, as ``run_live`` passes it; otherwise — residual /
    pure / gate policies, whose sent command is not the controller's — the AckGuard's acknowledgement count).  A withheld step sends nothing (the previous command stays active), its controllers are
    not asked (``ControllerBank.set_hold``), ``info["withheld"]`` flags it and its credit-aligned reward is that of
    the command that was actually active (``n_ticks = 0``, like a never-active command).  The guard sees only
    what a client sees (packets + its own log), never the twin's queue; ``info["backlog"]`` is that ground-truth
    queue for monitoring only.  ``guard_obs`` (default off: pre-guard checkpoints keep their obs dim) appends
    the guard state (in-flight count / (max_inflight + 1), will-send flag) to the observation.

Action (``action_mode``)
    a in [-1, 1]^2 (^3 for ``gate``); ``cmd = round(base + a * scale)`` clipped to the inset box.
    pure:       base = newest snapshot green + (Sg - 20), scale = max_delay_ticks * v_tick + 2T with
                v_tick = v_ref / (inter-snapshot interval / nominal_tick_ms) (the client cannot know the true
                tick period; 5.5 ms is the SPEC nominal — a classical T-hat estimate can replace it later);
    residual:   base = base_fn(state) (default: the pure base), scale = 2T.  ``base_fn`` may be
                ``controllers.residual_base_from_controllers(...)``: the env then adopts those controllers;
    gate:       third component g: g < 0 re-sends the previous command (still sends: SPEC section 4 idle rule);
    controller: ``controllers=`` (one ``chase.classical.base.Controller`` per env, or a zero-arg factory)
                decide the command: the env calls ``observe`` on every ingested packet (arrival time,
                ``abs_diff`` semantics whatever the wire uses) and ``command(t_send)`` at each send instant;
                the action passed to ``step`` is ignored (``None`` is fine).  ``diag_keys`` appends
                ``controller.diagnostics()`` values (fixed key order, missing -> 0) to the observation.

Reward
    ``step`` returns the immediate proxy (current packet flags + |diff|, see ``reward.proxy_reward``); the
    credit-aligned rewards arrive in ``info["aligned"]`` as ``(env, step_id, reward, n_ticks)`` tuples,
    ``n_ticks == 0`` meaning "never active" (see ``reward.RewardAligner``).  ``info["step_id"]`` holds the
    id of the command sent in this step, per env.
    ``shaping_in_window: false`` (default true = unchanged) zeroes the ``lam`` off-centre term (aligned: for the
    ticks scored until the next slot; proxy: this step's reward) in envs whose base controller reports
    ``window_diag_key`` (``jpf_in_window``) > 0.5 when this step's command is chosen; ``-1[flag]`` stays.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from chase.classical.eval_grid import AckGuard
from chase.envs.backends.sim import SimBackend
from chase.envs.controllers import ControllerBank
from chase.envs.obs import EnvState, ObsBuilder
from chase.envs.reward import PathStats, RewardAligner, proxy_reward
from chase.sim import bounds
from chase.sim.core import MS, load_spec, spec_values
from chase.sim.timing import load_profiles

__all__ = ["ACTION_MODES", "ChaseEnv", "EnvConfig", "load_env_config"]

ACTION_MODES = ("pure", "residual", "gate", "controller")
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
    command_clock_ms: float | None = None      # None = packet-driven; else one step per client clock slot
    command_clock_jitter_ms: float = 0.0       # Gaussian sigma on each slot instant (non-accumulating)
    inflight_guard: bool | None = None         # client-side AckGuard; None = on iff command_clock_ms is set
    max_inflight: int = 1                      # guard: no send while more commands are unacknowledged
    min_send_ms: float = 5.0                   # guard: rate floor between sends (SPEC section 4: >= 5 ms RX loop)
    guard_inflight_source: str = "controller"  # controller: in controller mode the controller's own count when it
                                               # has one (as run_live / eval_grid), else the AckGuard's acks;
                                               # auto: the bank controller's own count in every mode; ack: acks
    guard_obs: bool = False                    # append the guard state (2 features) to the observation
    shaping_in_window: bool = True             # False: no lam term while the base reports window_diag_key > 0.5
    window_diag_key: str = "jpf_in_window"     # the base controller's diagnostics key for "in the junction window"
    diag_keys: list = field(default_factory=list)  # controller.diagnostics() keys appended to the obs
    controller_kw: dict = field(default_factory=dict)  # extra ControllerConfig fields (pane guesses ...)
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
        controllers=None,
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
        if cfg.command_clock_ms is not None and float(cfg.command_clock_ms) <= 0:
            raise ValueError("command_clock_ms must be > 0 (or None for packet-driven steps)")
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
        # command clock
        self.clock_us: int | None = None if cfg.command_clock_ms is None else round(float(cfg.command_clock_ms) * MS)
        self.clock_jitter_us = float(cfg.command_clock_jitter_ms) * MS
        # controllers (controller mode, or adopted from a residual base built from controllers)
        if controllers is None and base_fn is not None and hasattr(base_fn, "bank"):
            controllers = base_fn.bank
        self.bank: ControllerBank | None = None
        if isinstance(controllers, ControllerBank):  # adopt it as is (a residual base_fn keeps calling it)
            if controllers.B != self.B:
                raise ValueError(f"controller bank has {controllers.B} controllers, the env has {self.B} envs")
            self.bank = controllers
            if cfg.controller_kw:
                self.bank.config_kw = dict(cfg.controller_kw)
        elif controllers is not None:
            self.bank = ControllerBank(controllers, self.B, config_kw=cfg.controller_kw)
        elif cfg.action_mode == "controller":
            raise ValueError("action_mode='controller' needs controllers= (a list of B controllers or a factory)")
        self.diag_keys = [str(k) for k in (cfg.diag_keys or [])]
        if self.bank is not None and self.diag_keys:
            extra_features, extra_dim = self._with_diagnostics(extra_features, extra_dim)
        # client-side in-flight guard (one AckGuard per env)
        guard_on = cfg.command_clock_ms is not None if cfg.inflight_guard is None else bool(cfg.inflight_guard)
        self.guards: list[AckGuard] | None = None
        if guard_on:
            self.guards = [AckGuard(obs_mode="abs_diff", max_inflight=int(cfg.max_inflight),
                                    min_send_ms=float(cfg.min_send_ms)) for _ in range(self.B)]
        self.send_ok = np.ones(self.B, bool)         # will the coming step's 'P' be sent (guard decision)
        self.n_withheld = np.zeros(self.B, np.int64)  # steps withheld by the guard since reset
        self.last_seq = np.full(self.B, -1, np.int64)  # seq of the last 'P' actually sent
        self.inflight_used = np.zeros(self.B, np.int64)  # the in-flight count of the last guard decision
        if cfg.guard_inflight_source not in ("controller", "auto", "ack"):
            raise ValueError("guard_inflight_source must be 'controller', 'auto' or 'ack', got "
                             f"{cfg.guard_inflight_source!r}")
        # per env: the controller's own in-flight estimator (``ctrl.delay.inflight``: FilterController's
        # DelayEstimator) — exactly what run_live's ControllerDriver / eval_grid.run_cell hand to may_send
        # (looked up at every decision: controllers rebuild their estimator on reset).  Default ('controller'):
        # only in controller mode, where the command sent is the controller's own (dithered to be identifiable);
        # with a residual on top the estimator's matching degrades (measured: harsh backlog up to 17-22 vs <= 4
        # with the acks).  'auto' (the interim default of 2026-09-25 13:xx) uses it in every mode.
        src = cfg.guard_inflight_source
        self._own_source = (self.guards is not None and self.bank is not None
                            and (src == "auto" or (src == "controller" and cfg.action_mode == "controller")))
        self.guard_obs = bool(cfg.guard_obs)
        if self.guard_obs:
            extra_features, extra_dim = self._with_guard_features(extra_features, extra_dim)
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
        self.t_send_used = np.zeros(self.B, np.int64)
        self.t0 = np.zeros(self.B, np.int64)          # command clock origin (first packet arrival)
        self.t_step = np.zeros(self.B, np.int64)      # current slot instant
        self.k_step = 0
        self.n_pkt_step = np.zeros(self.B, np.int64)  # packets ingested in the last step
        self.snap_tick = np.zeros(self.B, np.int64)
        self.last_cmd = np.zeros((self.B, 2), np.int32)
        self.last_base = np.zeros((self.B, 2))
        self.last_scale = np.zeros(self.B)
        self.state: EnvState | None = None
        self.aligner: RewardAligner | None = None
        self.path_stats: PathStats | None = None
        self.seed: int | None = None

    # ------------------------------------------------------------------------------------------ helpers
    def _with_diagnostics(self, user_fn, user_dim: int):
        """Append the controllers' diagnostics block after the user's extra features."""
        keys, bank_of = self.diag_keys, self

        def ef(st: EnvState) -> np.ndarray:
            assert bank_of.bank is not None
            d = bank_of.bank.diagnostics(keys)
            if user_fn is None:
                return d
            return np.concatenate([np.asarray(user_fn(st), np.float64).reshape(d.shape[0], -1), d], axis=1)

        return ef, int(user_dim) + len(keys)

    def _with_guard_features(self, user_fn, user_dim: int):
        """Append (guard in-flight / (max_inflight + 1), will-send flag) after every other extra feature."""
        env = self

        def ef(st: EnvState) -> np.ndarray:
            g = np.zeros((env.B, 2))
            if env.guards is not None:
                g[:, 0] = env.inflight_used / (float(env.cfg.max_inflight) + 1.0)
            g[:, 1] = env.send_ok
            if user_fn is None:
                return g
            return np.concatenate([np.asarray(user_fn(st), np.float64).reshape(env.B, -1), g], axis=1)

        return ef, int(user_dim) + 2

    def feature_names(self) -> list[str]:
        names = self.obs_builder.feature_names()
        n_guard = 2 if self.guard_obs else 0
        if self.diag_keys:
            end = len(names) - n_guard
            names[end - len(self.diag_keys):end] = [f"diag_{k}" for k in self.diag_keys]
        if n_guard:
            names[len(names) - 2:] = ["guard_inflight", "guard_send_ok"]
        return names

    def _own_inflight(self) -> list[int | None]:
        """Per env the controller's own in-flight count (``ctrl.delay.inflight``), None where there is none."""
        out: list[int | None] = [None] * self.B
        if not self._own_source or self.bank is None:
            return out
        for b, c in enumerate(self.bank.controllers):
            d = getattr(c, "delay", None)
            if d is not None and hasattr(d, "inflight"):
                out[b] = int(d.inflight)
        return out

    def guard_inflight(self) -> np.ndarray:
        """The in-flight count the guard decides on, per env (controller's own or the AckGuard's; 0 if off)."""
        out = np.zeros(self.B, np.int64)
        if self.guards is None:
            return out
        own = self._own_inflight()
        for b, g in enumerate(self.guards):
            out[b] = own[b] if own[b] is not None else g.inflight
        return out

    @property
    def guard_on(self) -> bool:
        return self.guards is not None

    def guard_diagnostics(self) -> dict[str, int]:
        """AckGuard counters summed over envs (+ ``withheld``); empty when the guard is off."""
        if self.guards is None:
            return {}
        out: dict[str, int] = {}
        for g in self.guards:
            for k, v in g.diagnostics().items():
                out[k] = out.get(k, 0) + int(v)
        out["withheld"] = int(self.n_withheld.sum())
        return out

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

    def _ingest_packet(self, pkt, mask) -> None:
        """One packet per (masked) env: observation builder, snapshot tick bookkeeping, controllers."""
        self.obs_builder.on_packet(pkt.t_us, pkt.gx, pkt.gy, pkt.f8, pkt.f9, pkt.ex, pkt.ey, mask=mask)
        snap = self.backend.last_pkt_snap_tick
        if mask is None:
            self.snap_tick = snap.copy()
            self.n_pkt_step += 1
        else:
            self.snap_tick[mask] = snap[mask]
            self.n_pkt_step += mask
        if self.bank is not None:
            diff = self.obs_builder.abs_diff(pkt.gx, pkt.gy, pkt.f8, pkt.f9, mask)
            self.bank.observe(pkt.t_us, pkt.gx, pkt.gy, diff, pkt.ex, pkt.ey, mask)
        if self.guards is not None:
            # raw bytes 8-15 with the per-env semantics of the obs builder's vote, exactly as run_live's
            # ControllerDriver (set_obs_mode: a semantics switch resets the guard)
            e = range(self.B) if mask is None else np.flatnonzero(mask).tolist()
            t, gx, gy, f8, f9 = pkt.t_us, pkt.gx, pkt.gy, pkt.f8, pkt.f9
            blue = self.obs_builder.mode_blue
            for b in e:
                g = self.guards[b]
                mode = "blue_pos" if blue[b] else "abs_diff"
                if mode != g.obs_mode:
                    g.obs_mode = mode
                    g.reset()
                g.observe(int(t[b]) / MS, int(gx[b]), int(gy[b]), int(f8[b]), int(f9[b]))

    def _guard_decide(self) -> None:
        """The guard's verdict for the coming step's send (at its send instant); controllers of withheld envs
        are put on hold so they are not asked for a command that will not be sent."""
        if self.guards is None:
            self.send_ok[:] = True
            return
        t = self.t_send_next
        own = self._own_inflight()
        for b, g in enumerate(self.guards):
            self.inflight_used[b] = own[b] if own[b] is not None else g.inflight
            self.send_ok[b] = self.last_seq[b] < 0 or g.may_send(int(t[b]) / MS, inflight=own[b])
        if self.bank is not None:
            self.bank.set_hold(~self.send_ok)

    def _next_slot(self) -> np.ndarray:
        assert self.clock_us is not None
        self.k_step += 1
        t = self.t0 + self.k_step * self.clock_us
        if self.clock_jitter_us > 0:
            t = t + np.rint(self.rng.normal(size=self.B) * self.clock_jitter_us).astype(np.int64)
        t = np.maximum(t, np.maximum(self.t_step, self.t_send_used) + 1)  # the client stays causal
        self.t_step = t
        return t

    def _advance(self, first: bool = False) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Move the client to its next observation instant; returns the twin's (tick, apply) records."""
        self.obs_builder.clear_step_flags()
        self.n_pkt_step[:] = 0
        if first or self.clock_us is None:
            pkt = self.backend.next_packet()
            ticks, applies = self.backend.drain()  # ticks before the first packet still count for the path stats
            self._ingest_packet(pkt, None)
            t_now = pkt.t_us
            if first:
                self.t0 = t_now.copy()
                self.t_step = t_now.copy()
                self.k_step = 0
        else:
            t_now = self._next_slot()
            batches = self.backend.packets_until(t_now)
            ticks, applies = self.backend.drain()
            for mask, pkt in batches:
                self._ingest_packet(pkt, mask)
            self.obs_builder.set_now(t_now)
        self.t_send_next = t_now + self.backend.client_delay_us()
        self._guard_decide()
        self.state = self.obs_builder.state(self.t_send_next, self.sg, self.two_t, self.speed, self.size,
                                            backend=self.backend)
        return ticks, applies

    def _obs(self) -> np.ndarray:
        assert self.state is not None
        return self.obs_builder.build(self.state)

    # ------------------------------------------------------------------------------------------ action
    def _lam_scale(self) -> np.ndarray:
        """Per-env multiplier of ``lam`` for this step (1, or 0 in the base's junction window when
        ``shaping_in_window`` is off).  Read after ``command_from_action``: the window state of this command."""
        if self.cfg.shaping_in_window or self.bank is None:
            return np.ones(self.B)
        w = self.bank.diagnostics([self.cfg.window_diag_key])[:, 0] > 0.5
        return np.where(w, 0.0, 1.0)

    def base_scale(self) -> tuple[np.ndarray, np.ndarray]:
        """(base (B, 2) float64, scale (B,) float64) for the current state (pure function of the state)."""
        st = self.state
        assert st is not None
        pure_base = st.green.astype(np.float64) + (st.sg - self.sb)[:, None]
        if self.action_mode == "controller":
            assert self.bank is not None
            return self.bank.command(st.t_send).astype(np.float64), st.two_t.copy()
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

    def clip_hi(self) -> np.ndarray:
        """(B, 2) far edge of the command clamp box: the nominal pane's inset edge, grown with the observed green
        extremes — the client's pane knowledge, the rule of the classical controllers' ``PaneEstimate`` /
        ``PaneBox``.  A fixed nominal edge (the pre-2026-09-26 behaviour) pinned blue at x = 1492 on
        ``pane_random`` panes wider than 1520 px (harsh / ood): up to 62 % Error % per path even for the oracle
        (``NOTES_harsh_anomaly.md``).  The app coerces to its true box anyway; the observed greens (clamped to that
        box by the app) never lead the far edge past it except by the packet noise."""
        return np.maximum(self.box_hi[None, :], self.obs_builder.gmax.astype(np.int64))

    def command_from_action(self, action) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """-> (cmd int32 (B, 2), base, scale, gated bool (B,)).  ``action`` is ignored in controller mode; envs
        whose send the guard withholds get the last command actually sent (nothing goes on the wire)."""
        if action is None or self.action_mode == "controller":
            a = np.zeros((self.B, self.act_dim))
        else:
            a = np.clip(np.asarray(action, np.float64).reshape(self.B, self.act_dim), -1.0, 1.0)
        base, scale = self.base_scale()
        cmd = np.rint(base + a[:, :2] * scale[:, None]).astype(np.int64)
        cmd = np.clip(cmd, self.box_lo, self.clip_hi()).astype(np.int32)
        gated = np.zeros(self.B, bool)
        if self.action_mode == "gate":
            st = self.state
            assert st is not None
            gated = (a[:, 2] < 0.0) & st.has_cmd
            cmd = np.where(gated[:, None], st.prev_cmd, cmd).astype(np.int32)
        if not self.send_ok.all():
            cmd = np.where(self.send_ok[:, None], cmd, self.last_cmd).astype(np.int32)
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
        if self.bank is not None:
            self.bank.reset(self.speed, self.size)
        self.aligner = RewardAligner(self.B, cfg.lam, self.two_t)
        self.path_stats = PathStats(self.B)
        self.step_id[:] = 0
        self.last_cmd[:] = 0
        self.t_send_used[:] = 0
        self.last_seq[:] = -1
        self.inflight_used[:] = 0
        self.n_withheld[:] = 0
        self.send_ok[:] = True
        if self.guards is not None:
            for g in self.guards:
                g.reset()
        # the client's 'C' on connect (the twin is already configured; this mirrors the wire traffic)
        self.backend.send_config(self.speed, self.size, twin.t_now + self.backend.client_delay_us())
        ticks, applies = self._advance(first=True)  # the first packet: t_0 of the command clock
        self.aligner.update(ticks, applies)
        self.path_stats.update(ticks)
        self.prev_path_id = twin.path_id.copy()
        obs = self._obs()
        return obs, self._info(np.zeros(self.B, bool), [], [], np.zeros(self.B, np.float32), np.zeros(self.B, bool),
                               withheld=np.zeros(self.B, bool))

    def step(self, action=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        assert self.aligner is not None and self.path_stats is not None, "call reset() first"
        send = self.send_ok.copy()
        cmd, base, scale, gated = self.command_from_action(action)
        t_send = self.t_send_next
        if send.all():
            seq = self.backend.send_position(cmd[:, 0], cmd[:, 1], t_send)
            self.obs_builder.on_command(t_send, cmd)
        else:
            seq = np.full(self.B, -1, np.int64)
            if send.any():
                seq = self.backend.send_position(cmd[:, 0], cmd[:, 1], t_send, mask=send)
                self.obs_builder.on_command(t_send, cmd, mask=send)
        withheld = ~send
        lam_scale = self._lam_scale()
        self.aligner.lam_scale = lam_scale
        ids = self.step_id.copy()
        # a withheld step is credited to the command that stays active (the last one sent)
        self.aligner.register(np.where(send, seq, self.last_seq), ids, self.snap_tick, withheld)
        self.last_seq = np.where(send, seq, self.last_seq)
        if self.guards is not None:
            for b in np.flatnonzero(send).tolist():
                self.guards[b].record_command(int(t_send[b]) / MS, int(cmd[b, 0]), int(cmd[b, 1]))
        self.n_withheld += withheld
        self.last_cmd, self.last_base, self.last_scale = cmd, base, scale
        self.t_send_used = np.where(send, t_send, self.t_send_used)
        ticks, applies = self._advance()
        aligned = self.aligner.update(ticks, applies)
        path_done = self.path_stats.update(ticks)
        st = self.state
        assert st is not None
        r = proxy_reward(st.ex, st.ey, st.diff, st.sg, self.sb, st.two_t, self.cfg.lam * lam_scale)
        twin = self.backend.twin
        assert twin is not None
        trunc = twin.path_id != self.prev_path_id
        self.prev_path_id = twin.path_id.copy()
        term = np.zeros(self.B, bool)
        obs = self._obs()
        info = self._info(trunc, aligned, path_done, r, gated, ids, withheld=withheld)
        self.step_id += 1
        return obs, r, term, trunc, info

    def _info(self, trunc, aligned, path_done, r, gated, ids=None, withheld=None) -> dict[str, Any]:
        twin = self.backend.twin
        assert twin is not None and self.aligner is not None and self.state is not None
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
            "t_now": self.state.t_now.copy(),           # client time of this observation (us)
            "t_send": self.t_send_used.copy(),          # send instant of the command of this step (us)
            "t_send_next": self.t_send_next.copy(),     # send instant the next step's command will use (us)
            "n_pkt_step": self.n_pkt_step.copy(),       # packets ingested in this step (always 1 packet-driven)
            "pending_cmds": self.backend.pending_cmds(),  # commands sent but not yet applied (ground truth)
            "withheld": withheld,             # this step's 'P' was withheld by the in-flight guard (per env)
            "backlog": self.backend.pending_cmds(),   # = pending_cmds: the app's command queue (monitoring only)
            "pkt_queue": self.backend.pkt_queue(),  # packets sent by the app, not yet ingested
            "guard_inflight": self.inflight_used.copy(),  # the client-side in-flight count the guard decided on
        }

    def close(self) -> None:
        return None
