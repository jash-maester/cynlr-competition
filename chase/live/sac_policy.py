"""A trained SAC run as a live-client ``Controller`` (``reset / observe / command / diagnostics``).

:class:`LiveSacPolicy` rebuilds, for ONE stream (B = 1), exactly what ``ChaseEnv`` + ``chase.rl.residual.build_env``
did in training and what ``chase.eval.harness`` (``sac:runs/<id>``) does in evaluation:

* the base controller (residual mode) in a :class:`chase.envs.controllers.ControllerBank` with the run's resolved
  knobs (``configs/classical_tuned.yaml`` of the tuned profile + ``base_kw``), fed every packet in ``abs_diff``
  semantics (the obs builder's own bytes 8-15 vote, like the env);
* the same :class:`chase.envs.obs.ObsBuilder` and extra features (:func:`chase.rl.delay_aware.build_features`,
  attached to a tiny env shim, so the same packet / command hooks run);
* the frozen observation normaliser (float64 numpy, bit-identical to ``RunningNormalizer.normalize``);
* the deterministic actor ``tanh(mu)``: TorchScript (``torch.jit.freeze`` of ``SAC.scriptable_actor``, no
  normaliser baked in), eager fallback;
* ``cmd = rint(base + clip(a * scale_mult) * 2T)`` clipped to the env's clip box (residual; far edge grown with the
  observed green extremes, ``ChaseEnv.clip_hi``), the blend-gate mapping (``action_mode: blend``,
  :func:`chase.rl.blend.blend_command`: ``g = min(1, 1 + a_g)``, ``c_lead + g (c_jpf - c_lead) + a_xy scale_mult 2T``
  with jpf's ``expose_lead`` on), or the pure / gate mapping; ``sync_base`` semantics: the base's delay log is
  overwritten with the command actually sent (also after the wire's CRLF dither, via :meth:`LiveSacPolicy.sent`);
* the base bank's diagnostics cache (:func:`chase.rl.features.install_diag_cache`, as ``build_env``), and
  profile-aware bases (``jpf`` / ``jpf_sa`` / ``lead_sa``) built with ``registry.make(name, profile, tuned=<frozen
  table>)`` so their internal lead gets lead's tuned knobs exactly as in training.

The order of work inside :meth:`command` is the env's: the observation is built first (the features read the
base's diagnostics *before* this step's ``command`` call, then ``bank.command(t_send)`` - memoised - gives the
base lead and the residual base), then the actor, then ``on_command`` + base sync.

Sources: :meth:`LiveSacPolicy.from_run` (a run dir: ``config.yaml`` + ``latest.pt`` / ``best.pt``; uses the
training code to resolve the config) or :meth:`LiveSacPolicy.from_bundle` (a directory written by
:func:`export_bundle` / ``scripts/export_policy.py``: resolved ``policy.json``, ``normalizer.npz``, ``actor.ts``,
``actor_state.pt``; imports no training code: ``chase.rl.residual`` / ``sac`` / ``trainer`` / ``chase.envs.chase_env``).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import yaml

from chase.classical import registry
from chase.envs.controllers import ControllerBank
from chase.envs.obs import ObsBuilder
from chase.rl.blend import blend_command, lead_commands
from chase.rl.delay_aware import CombinedFeatures, build_features
from chase.rl.features import install_diag_cache, raw_diagnostics
from chase.sim import bounds

__all__ = ["BUNDLE_FILES", "LiveSacPolicy", "PolicySpec", "export_bundle", "resolve_run_dir"]

REPO = Path(__file__).resolve().parents[2]
BUNDLE_VERSION = 1
BUNDLE_FILES = {
    "policy": "policy.json", "normalizer": "normalizer.npz", "actor_ts": "actor.ts", "actor_state": "actor_state.pt",
    "selfcheck": "selfcheck.npz", "manifest": "manifest.json", "config": "config.yaml", "knobs": "base_knobs.yaml",
}
_LAT_N = 1 << 16
GUARD_OFF = {"on": False, "max_inflight": 1, "min_send_ms": 5.0, "obs": False, "inflight_source": "auto"}


@dataclass
class PolicySpec:
    """Everything the live policy needs, fully resolved (JSON-serialisable: the bundle's ``policy.json``)."""

    action_mode: str                  # residual | blend | pure | gate
    obs_dim: int
    act_dim: int
    base: str | None                  # registry name of the base controller (residual)
    base_knobs: dict[str, Any]        # constructor knobs (tuned profile + base_kw), resolved
    tuned_profile: str | None         # profile whose tuned knobs were used
    sync_base: bool
    controller_kw: dict[str, Any]     # extra ControllerConfig fields of the env (usually {})
    features: dict[str, Any]          # FeatureConfig
    delay_features: dict[str, Any]    # DelayFeatureConfig (enabled False = off)
    diag_keys: list[str]              # env-level diagnostics block (EnvConfig.diag_keys)
    obs_kw: dict[str, Any]            # ObsBuilder: K, M, window, flag_window, min_isi_ms, jump_factor, turn_cos, inset
    nominal_tick_ms: float
    max_delay_ticks: float
    box_lo: list[int]
    box_hi: list[int]
    blue_size: int
    scoring: dict[str, Any]           # spec.yaml scoring values (2T from speed / size)
    scale_mult: float                 # residual scale multiplier (1 in pure / gate)
    actor_arch: dict[str, Any]        # hidden, activation, actor_layer_norm (eager fallback)
    train_cell: dict[str, Any]        # profile, speed, size, command_clock_ms of the training env
    guard: dict[str, Any] = field(default_factory=lambda: dict(GUARD_OFF))  # the env's client in-flight guard
    env_kw: dict[str, Any] = field(default_factory=dict)  # the run's raw env_kw
    # the tuned-knob table (``registry.load_tuned()``, restricted to the tuned profile + nominal) the base is built
    # with: profile-aware bases (jpf / jpf_sa / lead_sa) give lead's tuned knobs to their internal lead from it.
    # None (bundles before 2026-09-26): ``registry.make(base, **base_knobs)`` (exact for lead only)
    tuned_table: dict[str, Any] | None = None
    blend: dict[str, Any] | None = None   # blend mode: chase.rl.blend.BlendConfig (scale_mult, window_diag_key)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PolicySpec:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class _Normaliser:
    """Frozen ``RunningNormalizer.normalize``: ``clip((x - mean) / sqrt(var + eps))`` in float64 -> float32."""

    def __init__(self, mean, var, eps: float, clip: float, enabled: bool) -> None:
        self.mean = np.asarray(mean, np.float64)
        self.var = np.asarray(var, np.float64)
        self.eps, self.clip, self.enabled = float(eps), float(clip), bool(enabled)
        self.std = np.sqrt(self.var + self.eps)

    @classmethod
    def from_state(cls, st: dict[str, Any] | None, dim: int) -> _Normaliser:
        if st is None:
            return cls(np.zeros(dim), np.ones(dim), 1e-8, 10.0, False)
        return cls(st["mean"], st["var"], st["eps"], st["clip"], st["enabled"])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return np.asarray(x, np.float32)
        z = (np.asarray(x, np.float64) - self.mean) / self.std
        return np.clip(z, -self.clip, self.clip).astype(np.float32)

    def arrays(self) -> dict[str, np.ndarray]:
        return {"mean": self.mean, "var": self.var, "eps": np.float64(self.eps), "clip": np.float64(self.clip),
                "enabled": np.bool_(self.enabled)}


class _EagerActor(torch.nn.Module):
    def __init__(self, actor: torch.nn.Module) -> None:
        super().__init__()
        self.actor = actor.eval()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.actor(z)


def resolve_run_dir(token: str | Path) -> Path:
    p = Path(token)
    for cand in (p, REPO / p, REPO / "runs" / str(token)):
        if (cand / "config.yaml").exists():
            return cand.resolve()
    raise FileNotFoundError(f"run dir {token!r}: no config.yaml under {p}, {REPO / p} or runs/{token}")


def _stats(a: np.ndarray) -> dict[str, float]:
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "p50": round(float(np.percentile(a, 50)), 1), "p90": round(float(np.percentile(a, 90)), 1),
            "p99": round(float(np.percentile(a, 99)), 1), "max": round(float(a.max()), 1),
            "mean": round(float(a.mean()), 1)}


# ================================================================================================ the policy
class LiveSacPolicy:
    """A trained SAC policy behind the Controller protocol (module docstring).  Build with :meth:`from_run` or
    :meth:`from_bundle`; the driver calls ``reset(cfg)`` (speed / size / obs_mode), ``observe`` per packet,
    ``command(t_us)`` per send and optionally ``sent(t_us, x, y)`` with the coordinates actually sent."""

    name = "sac"

    def __init__(self, spec: PolicySpec, actor: torch.nn.Module, norm: _Normaliser, *, actor_kind: str,
                 meta: dict[str, Any] | None = None, threads: int | None = 1) -> None:
        if spec.action_mode not in ("residual", "blend", "pure", "gate"):
            raise ValueError(f"LiveSacPolicy: action_mode {spec.action_mode!r} is not a policy mode")
        if threads:
            torch.set_num_threads(int(threads))
        self.spec = spec
        self.actor = actor
        self.actor_kind = actor_kind
        self.norm = norm
        self.meta = dict(meta or {})
        self.residual = spec.action_mode == "residual"
        self.is_blend = spec.action_mode == "blend"
        self.uses_base = self.residual or self.is_blend   # the env's base is the controller bank
        self.box_lo = np.asarray(spec.box_lo, np.int64)
        self.box_hi = np.asarray(spec.box_hi, np.int64)
        self.sb = int(spec.blue_size)
        self.bank: ControllerBank | None = None
        self.last_g = 1.0
        self.last_in_window = False
        if self.uses_base:
            if not spec.base:
                raise ValueError(f"{spec.action_mode} policy without a base controller")
            name, knobs = spec.base, dict(spec.base_knobs)
            if spec.tuned_table is not None and spec.tuned_profile:  # = chase.rl.residual.make_base_factory
                prof, table = spec.tuned_profile, spec.tuned_table

                def factory():
                    return registry.make(name, profile=prof, tuned=table, **knobs)
            else:
                def factory():
                    return registry.make(name, **knobs)
            self.bank = ControllerBank(factory, 1, config_kw=spec.controller_kw)
            install_diag_cache(self.bank)                 # build_env does the same for every bank
            if self.is_blend:                             # chase.rl.blend.install_blend
                for c in self.bank.controllers:
                    if hasattr(c, "expose_lead"):
                        c.expose_lead = True
            self._time_base(self.bank.controllers[0])
        o = spec.obs_kw
        feat = build_features(1, spec.features, spec.delay_features, M=int(o["M"]))
        extra, extra_dim = feat, feat.dim
        if self.bank is not None and spec.diag_keys:  # ChaseEnv._with_diagnostics: user block, then diagnostics
            keys, bank = list(spec.diag_keys), self.bank

            def extra(st, _f=feat):
                d = bank.diagnostics(keys)
                return np.concatenate([np.asarray(_f(st), np.float64).reshape(1, -1), d], axis=1)

            extra_dim = feat.dim + len(keys)
        self.guard = None                 # the driver's AckGuard (only read when the policy observes it)
        g = dict(GUARD_OFF, **(spec.guard or {}))
        if g["obs"]:                      # ChaseEnv._with_guard_features: (in-flight / (max + 1), will-send)
            inner, gdiv = extra, float(g["max_inflight"]) + 1.0

            def extra(st, _f=inner):
                gf = np.zeros((1, 2))
                gf[0, 0] = self._guard_inflight() / gdiv
                gf[0, 1] = 1.0            # command() is only called for a send the guard allowed
                return np.concatenate([np.asarray(_f(st), np.float64).reshape(1, -1), gf], axis=1)

            extra_dim += 2
        self.ob = ObsBuilder(1, int(o["K"]), int(o["M"]), window=int(o["window"]), flag_window=int(o["flag_window"]),
                             extra_features=extra, extra_dim=extra_dim, inset=int(o["inset"]),
                             min_isi_ms=float(o["min_isi_ms"]), jump_factor=float(o["jump_factor"]),
                             turn_cos=float(o["turn_cos"]))
        if self.ob.obs_dim != spec.obs_dim:
            raise ValueError(f"obs_dim mismatch: builder {self.ob.obs_dim} vs actor {spec.obs_dim}")
        shim = SimpleNamespace(obs_builder=self.ob, bank=self.bank,
                               cfg=SimpleNamespace(nominal_tick_ms=float(spec.nominal_tick_ms)))
        feat.attach(shim)
        self.features = feat
        own = feat.delay.own if isinstance(feat, CombinedFeatures) else None
        self._own_delay = own[0] if own else None
        # latency rings (ns): total, thread CPU, and the stages (base controller, observation build incl. the
        # features and the base, normaliser, actor)
        self._stage = {k: np.zeros(_LAT_N, np.int64) for k in ("base", "build", "norm", "actor")}
        self._base_ns = 0
        self._lat_cmd = np.zeros(_LAT_N, np.int64)
        self._cpu_cmd = np.zeros(_LAT_N, np.int64)   # thread CPU time: the cost without pre-emption
        self._lat_obs = np.zeros(_LAT_N, np.int64)
        self.n_command = 0
        self.n_observe = 0
        self.n_sent_fixups = 0
        self.cfg = None
        self.last_a = np.zeros(spec.act_dim, np.float32)
        self.last_base = np.zeros(2)
        self.last_cmd = (0, 0)
        self._cmd_us = 0.0
        self.reset(None)

    # ------------------------------------------------------------------------------------------ builders
    @classmethod
    def from_run(cls, run_dir: str | Path, ckpt: str = "latest", *, profile: str | None = None,
                 actor: str = "torchscript", threads: int | None = 1) -> LiveSacPolicy:
        """Rebuild from a training run dir (``config.yaml`` + ``<ckpt>.pt``).  ``profile``: whose tuned base knobs
        (default: the run's training profile, last curriculum stage).  ``actor``: torchscript | eager."""
        spec, agent, norm_state, info = _resolve_run(run_dir, ckpt, profile)
        norm = _Normaliser.from_state(norm_state, spec.obs_dim)
        module, kind = _actor_from_agent(agent, actor)
        return cls(spec, module, norm, actor_kind=kind, meta=info, threads=threads)

    @classmethod
    def from_bundle(cls, bundle_dir: str | Path, *, actor: str = "auto", threads: int | None = 1,
                    selfcheck_tol: float = 1e-4) -> LiveSacPolicy:
        """Load a bundle written by :func:`export_bundle` (no training code).  ``actor``: auto (TorchScript, else
        the eager state dict) | torchscript | eager.  The stored self-check inputs are replayed through the loaded
        actor; a deviation above ``selfcheck_tol`` raises (a different torch build must not change the policy)."""
        d = Path(bundle_dir)
        spec = PolicySpec.from_dict(json.loads((d / BUNDLE_FILES["policy"]).read_text()))
        nz = np.load(d / BUNDLE_FILES["normalizer"])
        norm = _Normaliser(nz["mean"], nz["var"], float(nz["eps"]), float(nz["clip"]), bool(nz["enabled"]))
        module, kind, err = None, "", None
        if actor in ("auto", "torchscript"):
            try:
                module = torch.jit.load(str(d / BUNDLE_FILES["actor_ts"]), map_location="cpu").eval()
                kind = "torchscript"
            except Exception as e:  # fall back to the eager actor (any load failure)
                if actor == "torchscript":
                    raise
                err = f"{type(e).__name__}: {e}"
        if module is None:
            from chase.rl.networks import TanhGaussianActor

            st = torch.load(d / BUNDLE_FILES["actor_state"], map_location="cpu", weights_only=False)
            ar = st["arch"]
            net = TanhGaussianActor(spec.obs_dim, spec.act_dim, tuple(ar["hidden"]), ar["activation"],
                                    bool(ar.get("actor_layer_norm", False)))
            net.load_state_dict(st["state_dict"])
            module, kind = _EagerActor(net), "eager"
        manifest = {}
        if (d / BUNDLE_FILES["manifest"]).exists():
            manifest = json.loads((d / BUNDLE_FILES["manifest"]).read_text())
        meta = {"source": "bundle", "bundle": str(d), "run_id": manifest.get("run_id"), "ckpt": manifest.get("ckpt"),
                "manifest": manifest}
        if err:
            meta["torchscript_error"] = err
        pol = cls(spec, module, norm, actor_kind=kind, meta=meta, threads=threads)
        sc = d / BUNDLE_FILES["selfcheck"]
        if sc.exists():
            z = np.load(sc)
            with torch.no_grad():
                a = pol.actor(torch.from_numpy(z["z"])).numpy()
            dev = float(np.abs(a - z["a"]).max())
            pol.meta["selfcheck_max_abs_diff"] = dev
            if dev > selfcheck_tol:
                raise RuntimeError(f"bundle self-check failed: max |a - a_ref| = {dev:.3g} > {selfcheck_tol}")
        return pol

    # ------------------------------------------------------------------------------------------ protocol
    @property
    def delay(self):
        """The base controller's delay estimator when the env's guard counted in-flight commands with it
        (``guard_inflight_source: auto``): the live driver then hands its synced ``inflight`` to
        ``AckGuard.may_send`` exactly as the env does.  None otherwise — including ChaseEnv's default
        (``controller``, which in residual/pure mode means the AckGuard's own acks), where the driver uses the acks."""
        if self.bank is None or (self.spec.guard or {}).get("inflight_source", "auto") != "auto":
            return None
        d = getattr(self.bank.controllers[0], "delay", None)
        return d if hasattr(d, "inflight") else None

    def attach_guard(self, guard) -> None:
        """The driver's in-flight guard (read by the ``guard_obs`` features of runs trained with them)."""
        self.guard = guard

    def _guard_inflight(self) -> int:
        """``ChaseEnv.guard_inflight`` for B = 1: the base's own count (auto source) else the AckGuard's."""
        d = self.delay
        if d is not None:
            return int(d.inflight)
        return int(self.guard.inflight) if self.guard is not None else 0

    @property
    def base_controller(self):
        return None if self.bank is None else self.bank.controllers[0]

    def reset(self, cfg) -> None:
        """``cfg``: a ``ControllerConfig`` (speed / size / obs_mode) or None (the training cell)."""
        self.cfg = cfg
        speed = int(cfg.speed) if cfg is not None else int(np.asarray(self.spec.train_cell["speed"]).reshape(-1)[0])
        size = float(cfg.size) if cfg is not None else float(np.asarray(self.spec.train_cell["size"]).reshape(-1)[0])
        self.speed_a = np.full(1, speed, np.int32)
        self.size_a = np.full(1, size, np.float64)
        self.sg = np.asarray(bounds.green_size(self.size_a), np.int32).reshape(1)
        self.two_t = 2.0 * np.asarray(bounds.tolerance(self.speed_a.astype(np.float64), self.size_a,
                                                       self.spec.scoring), np.float64).reshape(1)
        self.ob.reset()  # (+ the features' hooks)
        if self.bank is not None:
            self.bank.reset(self.speed_a, self.size_a)
        if cfg is not None and getattr(cfg, "obs_mode", "abs_diff") == "blue_pos":
            self.ob.mode_blue[:] = True  # the backend already knows; the builder's own vote may still flip it
        self.last_cmd = (0, 0)

    def observe(self, t_us: int, gx: int, gy: int, f8: int, f9: int, ex: bool, ey: bool) -> None:
        """One packet (raw bytes 8-15; the obs builder converts to ``abs_diff`` for the base, like the env)."""
        t0 = time.perf_counter_ns()
        t = np.array([t_us], np.int64)
        gxa, gya = np.array([gx], np.int32), np.array([gy], np.int32)
        f8a, f9a = np.array([f8], np.int32), np.array([f9], np.int32)
        exa, eya = np.array([bool(ex)]), np.array([bool(ey)])
        self.ob.on_packet(t, gxa, gya, f8a, f9a, exa, eya)
        if self.bank is not None:
            diff = self.ob.abs_diff(gxa, gya, f8a, f9a)
            self.bank.observe(t, gxa, gya, diff, exa, eya)
        self._lat_obs[self.n_observe % _LAT_N] = time.perf_counter_ns() - t0
        self.n_observe += 1

    def command(self, t_us: int, t_send_us: int | None = None) -> tuple[int, int]:
        """Blue top-left to send now.  ``t_us`` = the observation instant (the env's slot ``t_now``), ``t_send_us``
        = the send instant the base / features see (default ``t_us``; the env adds its client compute delay)."""
        t0 = time.perf_counter_ns()
        c0 = time.thread_time_ns()
        sp = self.spec
        t_send = np.array([int(t_us if t_send_us is None else t_send_us)], np.int64)
        self.ob.set_now(np.array([int(t_us)], np.int64))
        st = self.ob.state(t_send, self.sg, self.two_t, self.speed_a, self.size_a)
        self._base_ns = 0
        obs = self.ob.build(st)                       # features first (the env's order: _obs() before step())
        t1 = time.perf_counter_ns()
        base, scale = self._base_scale(st)
        t2 = time.perf_counter_ns()
        z = self.norm(obs)
        t3 = time.perf_counter_ns()
        with torch.no_grad():
            a = self.actor(torch.from_numpy(z)).numpy().reshape(1, -1).astype(np.float32)
        t4 = time.perf_counter_ns()
        i = self.n_command % _LAT_N
        self._stage["base"][i] = self._base_ns
        self._stage["build"][i] = (t1 - t0) + (t2 - t1)
        self._stage["norm"][i] = t3 - t2
        self._stage["actor"][i] = t4 - t3
        if self.residual and sp.scale_mult != 1.0:
            a = a.copy()
            a[:, :2] *= sp.scale_mult
        af = np.clip(np.asarray(a, np.float64).reshape(1, sp.act_dim), -1.0, 1.0)
        # far edge grown with the observed green extremes (ChaseEnv.clip_hi; a fixed 1520 x 1170 edge pinned blue at
        # x = 1492 on wider panes: chase/envs/NOTES_harsh_anomaly.md)
        hi = np.maximum(self.box_hi[None, :], self.ob.gmax.astype(np.int64))
        if self.is_blend:                                 # chase.rl.blend.install_blend's command_from_action
            assert self.bank is not None
            c_lead = lead_commands(self.bank, base)
            cmd, _b, g = blend_command(c_lead, base, af, st.two_t, float(sp.scale_mult), self.box_lo, hi)
            self.last_g = float(g[0])
            key = (sp.blend or {}).get("window_diag_key", "jpf_in_window")
            self.last_in_window = bool(self.bank.diagnostics([key])[0, 0] > 0.5)
        else:
            cmd = np.rint(base + af[:, :2] * scale[:, None]).astype(np.int64)
            cmd = np.clip(cmd, self.box_lo, hi).astype(np.int32)
        if sp.action_mode == "gate" and af[0, 2] < 0.0 and bool(st.has_cmd[0]):
            cmd = st.prev_cmd.astype(np.int32).copy()
        self.ob.on_command(t_send, cmd)
        x, y = int(cmd[0, 0]), int(cmd[0, 1])
        if self.uses_base and sp.sync_base:
            self._sync_base(x, y)
        self.last_a = a.reshape(-1)
        self.last_base = base.reshape(-1)
        self.last_cmd = (x, y)
        dt = time.perf_counter_ns() - t0
        self._cpu_cmd[self.n_command % _LAT_N] = time.thread_time_ns() - c0
        self._lat_cmd[self.n_command % _LAT_N] = dt
        self._cmd_us = dt / 1000.0
        self.n_command += 1
        return x, y

    def sent(self, t_us: int, x: int, y: int) -> None:
        """The coordinates that actually went on the wire (after the backend's CRLF dither): the obs builder's
        command history, the own delay estimator and (``sync_base``) the base's delay log are corrected."""
        x, y = int(x), int(y)
        if (x, y) == self.last_cmd or self.ob.n_cmd[0] == 0:
            return
        self.n_sent_fixups += 1
        if self.ob.n_cmd[0] == 1:
            self.ob.cmd_xy[0, :] = (x, y)
        else:
            self.ob.cmd_xy[0, 0] = (x, y)
        if self._own_delay is not None and self._own_delay.log:
            last = self._own_delay.log[-1]
            last.x, last.y = x, y
        if self.uses_base and self.spec.sync_base:
            self._sync_base(x, y)
        self.last_cmd = (x, y)

    def diagnostics(self) -> dict:
        d: dict[str, Any] = {}
        if self.bank is not None:  # through the diagnostics cache: the command's own dict (no recompute)
            d.update(raw_diagnostics(self.bank)[0] or {})
        a = self.last_a
        d.update({"a_x": float(a[0]), "a_y": float(a[1]), "abs_a": float(np.abs(a[:2]).mean()),
                  "base_x": float(self.last_base[0]), "base_y": float(self.last_base[1]),
                  "policy_cmd_us": self._cmd_us})
        if self.is_blend:
            d.update({"blend_g": self.last_g, "blend_in_window": float(self.last_in_window)})
        return d

    # ------------------------------------------------------------------------------------------ internals
    def _base_scale(self, st) -> tuple[np.ndarray, np.ndarray]:
        """``ChaseEnv.base_scale`` for B = 1 (blend: the env runs in residual mode, base = c_jpf)."""
        if self.uses_base:
            assert self.bank is not None
            return self.bank.command(st.t_send).astype(np.float64), st.two_t.copy()
        base = st.green.astype(np.float64) + (st.sg - self.sb)[:, None]
        v_tick = st.v_ref / np.maximum(st.isi_ms / float(self.spec.nominal_tick_ms), 1e-3)
        return base, float(self.spec.max_delay_ticks) * v_tick + st.two_t

    def _time_base(self, ctrl) -> None:
        """Wrap the base controller's ``command`` on the instance to time it (the latency breakdown)."""
        inner = ctrl.command
        pol = self

        def command(t_us):
            t0 = time.perf_counter_ns()
            out = inner(t_us)
            pol._base_ns += time.perf_counter_ns() - t0
            return out

        ctrl.command = command

    def _sync_base(self, x: int, y: int) -> None:
        """``chase.rl.residual.sync_base_commands`` for one controller."""
        assert self.bank is not None
        for c in self.bank.controllers:
            log = getattr(getattr(c, "delay", None), "log", None)
            if not log:
                continue
            last = log[-1]
            if last.x != x or last.y != y:
                last.x, last.y = x, y
                d = getattr(c, "last", None)
                if isinstance(d, dict):
                    d["cmd_x"], d["cmd_y"] = x, y

    def latency_stats(self) -> dict[str, dict[str, float]]:
        """µs per ``command`` (base + features + normaliser + actor + book-keeping; wall clock and thread CPU
        time, which excludes pre-emption) and per ``observe`` (wall)."""
        nc, no = min(self.n_command, _LAT_N), min(self.n_observe, _LAT_N)
        st = self._stage
        out = {"command_us": _stats(self._lat_cmd[:nc] / 1000.0), "command_cpu_us": _stats(self._cpu_cmd[:nc] / 1000.0),
               "observe_us": _stats(self._lat_obs[:no] / 1000.0)}
        if nc:
            out["stages_us"] = {  # p50 / p99 per stage; obs = build - base (ObsBuilder + features)
                "base": _stats(st["base"][:nc] / 1000.0), "obs_features": _stats((st["build"][:nc] - st["base"][:nc]) / 1000.0),
                "norm": _stats(st["norm"][:nc] / 1000.0), "actor": _stats(st["actor"][:nc] / 1000.0),
                "other": _stats((self._lat_cmd[:nc] - st["build"][:nc] - st["norm"][:nc] - st["actor"][:nc]) / 1000.0)}
        return out

    def describe(self) -> dict[str, Any]:
        sp = self.spec
        return {"action_mode": sp.action_mode, "base": sp.base, "base_knobs": sp.base_knobs, "blend": sp.blend,
                "tuned_profile": sp.tuned_profile, "obs_dim": sp.obs_dim, "scale_mult": sp.scale_mult,
                "actor": self.actor_kind, "train_cell": sp.train_cell, "guard": sp.guard,
                **{k: v for k, v in self.meta.items() if k in ("source", "run_id", "run_dir", "bundle", "ckpt",
                                                                "ckpt_step", "selfcheck_max_abs_diff")}}


# ================================================================================================ run -> spec
def _resolve_run(run_dir, ckpt: str, profile: str | None):
    """(PolicySpec, SAC agent, normaliser state, info) from a run dir, via the training code's own resolution."""
    from chase.envs.chase_env import load_env_config
    from chase.rl.residual import EnvSpec, ResidualConfig
    from chase.rl.sac import SAC
    from chase.sim.core import load_spec, spec_values

    rd = resolve_run_dir(run_dir)
    cfg = yaml.safe_load((rd / "config.yaml").read_text()) or {}
    es = EnvSpec.from_dict(cfg.get("env"))
    train_profile = es.profile_at(1 << 62)
    prof = profile or train_profile
    ec = load_env_config(n_envs=1, action_mode=es.action_mode, command_clock_ms=es.command_clock_ms,
                         **dict(es.env_kw))
    sp = Path(ec.spec_path)
    spec_yaml = load_spec(sp if sp.is_absolute() else REPO / sp)
    geom = spec_values(spec_yaml["geometry"])
    inset = int(geom["clamp_margin"])
    ck = rd / (ckpt if ckpt.endswith(".pt") else f"{ckpt}.pt")
    agent, extra = SAC.from_checkpoint(ck, "cpu")
    uses_base = es.action_mode in ("residual", "blend")
    knobs: dict[str, Any] = {}
    table: dict[str, Any] | None = None
    if uses_base:
        if es.base_tuned:
            full = registry.load_tuned()
            per = full.get(es.base, {})
            knobs.update(per.get(prof) or per.get("nominal", {}) or {})   # = registry.make's merge
            table = {k: {p: v[p] for p in (prof, "nominal") if p in v} for k, v in full.items()}
        knobs.update(dict(es.base_kw))
    blend_cfg = None
    if es.action_mode == "blend":
        from chase.rl.blend import BlendConfig

        blend_cfg = asdict(BlendConfig.from_dict(es.blend))
    from chase.rl.delay_aware import DelayFeatureConfig
    from chase.rl.features import FeatureConfig

    rc = ResidualConfig.from_dict(cfg.get("residual"))
    ac = agent.cfg
    spec = PolicySpec(
        action_mode=es.action_mode, obs_dim=int(agent.obs_dim), act_dim=int(agent.act_dim),
        base=es.base if uses_base else None, base_knobs=_plain(knobs),
        tuned_profile=prof if (uses_base and es.base_tuned) else None,
        sync_base=bool(es.sync_base), controller_kw=_plain(dict(ec.controller_kw or {})),
        features=_plain(asdict(FeatureConfig.from_dict(es.features))),
        delay_features=_plain(asdict(DelayFeatureConfig.from_dict(es.delay_features))),
        diag_keys=[str(k) for k in (ec.diag_keys or [])],
        obs_kw={"K": int(ec.K), "M": int(ec.M), "window": int(ec.window), "flag_window": int(ec.flag_window),
                "min_isi_ms": float(ec.min_isi_ms), "jump_factor": float(ec.jump_factor),
                "turn_cos": float(ec.turn_cos), "inset": inset},
        nominal_tick_ms=float(ec.nominal_tick_ms), max_delay_ticks=float(ec.max_delay_ticks),
        box_lo=[inset, inset], box_hi=[int(geom["pane_w"]) - inset, int(geom["pane_h"]) - inset],
        blue_size=int(geom["blue_size"]), scoring=_plain(spec_values(spec_yaml["scoring"])),
        scale_mult=(float(rc.scale_mult) if es.action_mode == "residual"
                    else float(blend_cfg["scale_mult"]) if blend_cfg is not None else 1.0),
        actor_arch={"hidden": [int(h) for h in ac.hidden], "activation": ac.activation,
                    "actor_layer_norm": bool(ac.actor_layer_norm)},
        train_cell={"profile": train_profile, "speed": _plain(es.speed), "size": _plain(es.size),
                    "command_clock_ms": es.command_clock_ms,
                    # per-reset (speed, size) cells / profile mix of the training env (ResetRandomiser; None = off)
                    "cells": _plain(es.cells) if es.cells else None,
                    "profile_mix": _plain(es.profile_mix) if es.profile_mix else None},
        guard=_guard_of(ec),
        env_kw=_plain(dict(es.env_kw)),
        tuned_table=_plain(table) if table is not None else None,
        blend=_plain(blend_cfg),
    )
    info = {"source": "run", "run_dir": str(rd), "run_id": rd.name, "ckpt": ck.stem,
            "ckpt_step": int(extra.get("step", -1)) if isinstance(extra, dict) else -1}
    return spec, agent, (extra or {}).get("normalizer"), info


def _guard_of(ec) -> dict[str, Any]:
    """The env's in-flight guard settings (EnvConfig; pre-guard envs: off)."""
    if not hasattr(ec, "max_inflight"):
        return dict(GUARD_OFF)
    ig = getattr(ec, "inflight_guard", None)
    on = (ec.command_clock_ms is not None) if ig is None else bool(ig)
    return {"on": bool(on), "max_inflight": int(ec.max_inflight), "min_send_ms": float(ec.min_send_ms),
            "obs": bool(getattr(ec, "guard_obs", False)),
            "inflight_source": str(getattr(ec, "guard_inflight_source", "ack"))}


def _plain(v):
    """YAML / numpy scalars -> JSON-able Python."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


def _actor_from_agent(agent, kind: str = "torchscript") -> tuple[torch.nn.Module, str]:
    """The deterministic actor without a baked normaliser: TorchScript (frozen) or the eager module."""
    module = agent.scriptable_actor(None).eval()
    if kind == "eager":
        return module, "eager"
    return torch.jit.freeze(torch.jit.script(module).eval()), "torchscript"


# ================================================================================================ bundle
def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def export_bundle(run_dir: str | Path, out_dir: str | Path, ckpt: str = "latest", *, profile: str | None = None,
                  manifest_extra: dict[str, Any] | None = None, n_selfcheck: int = 16) -> Path:
    """Write a self-contained policy bundle (see :data:`BUNDLE_FILES`) from a run dir; returns ``out_dir``."""
    spec, agent, norm_state, info = _resolve_run(run_dir, ckpt, profile)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    norm = _Normaliser.from_state(norm_state, spec.obs_dim)
    agent.export_torchscript(out / BUNDLE_FILES["actor_ts"], normalizer=None)
    torch.save({"state_dict": agent.actor.state_dict(), "arch": spec.actor_arch}, out / BUNDLE_FILES["actor_state"])
    np.savez(out / BUNDLE_FILES["normalizer"], **norm.arrays())
    (out / BUNDLE_FILES["policy"]).write_text(json.dumps(asdict(spec), indent=1), encoding="utf-8")
    (out / BUNDLE_FILES["knobs"]).write_text(yaml.safe_dump(
        {"base": spec.base, "tuned_profile": spec.tuned_profile, "knobs": spec.base_knobs}, sort_keys=True), encoding="utf-8")
    shutil.copyfile(Path(info["run_dir"]) / "config.yaml", out / BUNDLE_FILES["config"])
    # self-check: normalised-space inputs and the eager actor's outputs (replayed at load time)
    rng = np.random.default_rng(0)
    z = np.clip(rng.normal(size=(n_selfcheck, spec.obs_dim)), -norm.clip, norm.clip).astype(np.float32)
    with torch.no_grad():
        a = agent.scriptable_actor(None).eval()(torch.from_numpy(z)).numpy()
    np.savez(out / BUNDLE_FILES["selfcheck"], z=z, a=a)
    manifest = {
        "bundle_version": BUNDLE_VERSION, "run_id": info["run_id"], "run_dir": info["run_dir"], "ckpt": info["ckpt"],
        "ckpt_step": info["ckpt_step"], "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "torch": torch.__version__, "numpy": np.__version__, "action_mode": spec.action_mode, "base": spec.base,
        "tuned_profile": spec.tuned_profile, "obs_dim": spec.obs_dim, "train_cell": spec.train_cell,
        **(manifest_extra or {}),
    }
    manifest["files"] = {k: {"name": v, "sha256": _sha256(out / v)} for k, v in BUNDLE_FILES.items()
                         if k != "manifest" and (out / v).exists()}
    (out / BUNDLE_FILES["manifest"]).write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    return out
