"""Residual SAC on ChaseEnv (RS-1, plans/05 A2) and the shared Chase training loop (pure / residual / gate).

Residual policy
    obs  = env obs (+ :mod:`chase.rl.features` extras); action ``a`` in [-1, 1]^2;
    cmd  = base(t) + a * scale_mult * 2T   (the env's residual scale is 2T; ``scale_mult`` <= 1 shrinks it,
           see NOTES_residual.md for why > 1 needs an env change);
    the actor's last layer is zero-initialised so the deterministic policy at step 0 *is* the base controller
    (identical commands); an optional L2 penalty ``l2_penalty * |a|^2`` is subtracted from the reward;
    critic warm-start: for ``warmup_steps`` the env is driven with ``a = 0 + N(0, warm_noise)`` and only the
    critic (+ Polyak target) is updated, so the actor starts moving from an informed critic.

The loop (:class:`ChaseTrainer`) reuses the core :class:`chase.rl.trainer.Trainer` (agent, normaliser, replay,
loggers, checkpoints) and replaces ``train``/``evaluate``: transitions go through the env's credit-aligned
collector (``reward_mode: aligned``) or the proxy collector; eval is the app's metric (per-path Error % over
held-out seeds >= 100000, deterministic policy): mean / p95 / pass rate (< 1 %).
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from chase.classical.registry import make as make_controller
from chase.envs.chase_env import ChaseEnv
from chase.envs.collector import AlignedCollector, ProxyCollector
from chase.envs.controllers import residual_base_from_controllers
from chase.rl.aux_head import AuxConfig, AuxTrainer
from chase.rl.delay_aware import build_features
from chase.rl.sac import SAC, SACConfig
from chase.rl.trainer import TrainConfig, Trainer

__all__ = [
    "REGISTRY_FIELDS", "ChaseTrainConfig", "ChaseTrainer", "EnvSpec", "PenalisedBuffer", "ResidualConfig",
    "append_registry", "build_env", "config_hash", "critic_update", "evaluate_error", "git_commit",
    "sync_base_commands",
]


# ================================================================================================ configs
@dataclass
class EnvSpec:
    """The ``env`` section of ``configs/sac_residual.yaml`` (what :func:`build_env` needs)."""

    profile: str = "nominal"
    curriculum: list[dict[str, Any]] | None = None   # [{profile: ideal, until: 200000}, {profile: nominal}]
    speed: Any = 200                                  # scalar or list (sampled per env at every reset)
    size: Any = 50
    command_clock_ms: float | None = 5.5
    command_clock_jitter_ms: float = 0.0
    action_mode: str = "residual"                     # pure | residual | gate
    base: str = "lead"                                # registry name of the base controller (residual mode)
    base_kw: dict[str, Any] = field(default_factory=dict)
    base_tuned: bool = True                           # prepend configs/classical_tuned.yaml knobs for the profile
    sync_base: bool = True                            # tell the base's delay estimator the command actually sent
    reward_mode: str = "aligned"                      # aligned | proxy
    lam: float = 0.1
    n_envs: int = 32
    reset_every_steps: int = 0                        # 0 = never (paths run continuously); else resample speed/size
    features: dict[str, Any] | None = None            # chase.rl.features.FeatureConfig (None = defaults)
    delay_features: dict[str, Any] | bool | None = None  # chase.rl.delay_aware.DelayFeatureConfig (None = off)
    env_kw: dict[str, Any] = field(default_factory=dict)  # any other EnvConfig field (K, M, window, ...)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> EnvSpec:
        d = dict(d or {})
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def profile_at(self, step: int) -> str:
        if not self.curriculum:
            return self.profile
        for stage in self.curriculum:
            until = stage.get("until")
            if until is None or step < int(until):
                return str(stage.get("profile", self.profile))
        return str(self.curriculum[-1].get("profile", self.profile))


@dataclass
class ResidualConfig:
    scale_mult: float = 1.0      # residual scale = scale_mult * 2T (<= 1)
    l2_penalty: float = 0.0      # reward -= l2_penalty * |a|^2
    warm_noise: float = 0.1      # std of the Gaussian exploration noise around a = 0 during the warm-start
    init_std: float = 0.1        # actor's initial pre-tanh std (zero-init actors)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> ResidualConfig:
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class ChaseTrainConfig(TrainConfig):
    """Core :class:`TrainConfig` + the Chase-specific knobs.  ``warmup_steps`` is the warm-start length."""

    warm_mode: str = "base"        # base: a = 0 + noise, critic-only updates | uniform: random a, no updates
    eval_envs: int = 8             # parallel envs of the eval env
    eval_paths: int = 32           # completed paths per periodic eval (over eval_envs envs)
    final_eval_paths: int = 96     # paths of the final eval (seed eval_seed + 1)
    wall_budget_s: float | None = None
    threads: int | None = None     # torch.set_num_threads (None = leave as is)
    eval_max_steps: int = 20_000   # safety cap per eval (batched steps)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ChaseTrainConfig:
        d = dict(d)
        if "eval_info_keys" in d:
            d["eval_info_keys"] = tuple(d["eval_info_keys"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ================================================================================================ env
def make_base_factory(spec: EnvSpec, profile: str) -> Callable[[], Any]:
    name, kw, tuned = spec.base, dict(spec.base_kw), spec.base_tuned

    def factory():
        return make_controller(name, profile=profile if tuned else None, tuned=True if tuned else None, **kw)

    return factory


def build_env(spec: EnvSpec, n_envs: int | None = None, profile: str | None = None) -> ChaseEnv:
    """A ChaseEnv per ``spec`` with the extra features attached (``env.features``); call ``reset`` yourself."""
    B = int(n_envs or spec.n_envs)
    profile = profile or spec.profile_at(0)
    feat = build_features(B, spec.features, spec.delay_features, M=int(spec.env_kw.get("M", 6)))
    kw: dict[str, Any] = dict(spec.env_kw)
    if spec.action_mode == "residual":
        kw["base_fn"] = residual_base_from_controllers(make_base_factory(spec, profile), B)
    env = ChaseEnv(
        n_envs=B, profile=profile, speed=spec.speed, size=spec.size, action_mode=spec.action_mode,
        reward_mode=spec.reward_mode, lam=spec.lam, command_clock_ms=spec.command_clock_ms,
        command_clock_jitter_ms=spec.command_clock_jitter_ms, extra_features=feat, extra_dim=feat.dim, **kw,
    )
    feat.attach(env)
    env.features = feat  # type: ignore[attr-defined]
    if spec.action_mode == "residual" and spec.sync_base:
        sync_base_commands(env)
    return env


def sync_base_commands(env: ChaseEnv) -> int:
    """Tell the base controllers what the env *actually* sent (``base + a * scale``, rounded, clipped).

    ``FilterController.command`` registers its own command in its ``DelayEstimator`` (``delay.log``) and matches
    the blue echo of later packets against that log to estimate the send->apply delay.  With a residual on top the
    echo never matches (measured: ``n_unmatched`` 0 -> 1220 / 1230 packets, d-hat 0.7 -> 14 ms, the base alone
    2.3 -> 6.5 % Error at a constant a = -0.1), so the residual would be fighting a broken base.  This wraps
    ``env.command_from_action`` on the instance and overwrites the newest log entry (and the ``cmd_x/y``
    diagnostics) of every controller that has a ``delay.log`` with the sent command.  Returns the number of
    controllers hooked (0 for bases without a delay estimator, e.g. ``spline`` / ``hedge``: nothing to sync).
    """
    bank = env.bank
    if bank is None or getattr(env, "_base_sync_hooked", False):
        return 0
    ctrls = [c for c in bank.controllers if getattr(getattr(c, "delay", None), "log", None) is not None]
    if not ctrls:
        return 0
    orig = env.command_from_action
    idx = [b for b, c in enumerate(bank.controllers) if c in ctrls]

    def command_from_action(action):
        cmd, base, scale, gated = orig(action)
        for b, c in zip(idx, ctrls):
            log = c.delay.log
            if not log:
                continue
            last = log[-1]
            x, y = int(cmd[b, 0]), int(cmd[b, 1])
            if last.x != x or last.y != y:
                last.x, last.y = x, y
                d = getattr(c, "last", None)
                if isinstance(d, dict):
                    d["cmd_x"], d["cmd_y"] = x, y
        return cmd, base, scale, gated

    env.command_from_action = command_from_action  # type: ignore[method-assign]
    env._base_sync_hooked = True  # type: ignore[attr-defined]
    return len(ctrls)


# ================================================================================================ pieces
class PenalisedBuffer:
    """Replay wrapper: ``rew -= l2 * |a|^2`` on insertion (the residual regulariser); everything else delegates."""

    def __init__(self, buffer, l2: float) -> None:
        self.buffer = buffer
        self.l2 = float(l2)

    def add(self, obs, act, rew, next_obs, done, episode_end=None) -> None:
        if self.l2 > 0:
            a = np.asarray(act, np.float32)
            rew = np.asarray(rew, np.float32) - self.l2 * (a * a).sum(axis=-1)
        self.buffer.add(obs, act, rew, next_obs, done, episode_end)

    def sample(self, batch_size: int, device="cpu"):
        return self.buffer.sample(batch_size, device)

    def __len__(self) -> int:
        return len(self.buffer)

    def __getattr__(self, name: str):
        return getattr(self.buffer, name)


def critic_update(agent: SAC, batch: dict[str, torch.Tensor]) -> dict[str, float]:
    """Critic step + Polyak only (warm-start): the actor and the temperature are left untouched."""
    c = agent.cfg
    obs, act, rew = batch["obs"], batch["act"], batch["rew"]
    next_obs, done, disc = batch["next_obs"], batch["done"], batch["disc"]
    alpha = agent.log_alpha.exp().detach()
    with torch.no_grad():
        next_a, next_logp = agent.actor.sample(next_obs)
        tq1, tq2 = agent.critic_target(next_obs, next_a)
        y = rew + disc * (1.0 - done) * (torch.min(tq1, tq2) - alpha * next_logp)
    q1, q2 = agent.critic(obs, act)
    loss = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
    agent.critic_opt.zero_grad(set_to_none=True)
    loss.backward()
    if c.max_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(agent.critic.parameters(), c.max_grad_norm)
    agent.critic_opt.step()
    with torch.no_grad():
        for p, pt in zip(agent.critic.parameters(), agent.critic_target.parameters()):
            pt.mul_(1.0 - c.tau).add_(p, alpha=c.tau)
    agent.n_updates += 1
    return {"critic_loss": float(loss.item()), "alpha": float(alpha.item()), "q1_mean": float(q1.mean().item()),
            "q_target_mean": float(y.mean().item()), "q_abs_max": float(q1.abs().max().item()),
            "entropy": float(-next_logp.mean().item())}


def set_actor_init_std(agent: SAC, init_std: float) -> None:
    """Set the pre-tanh std of a (zero-init) actor: ``log_std`` bias of the output layer."""
    last = agent.actor.net[-1]
    with torch.no_grad():
        last.bias[agent.act_dim:].fill_(float(np.log(init_std)))


@torch.no_grad()
def evaluate_error(env: ChaseEnv, act_fn: Callable[[np.ndarray], np.ndarray], n_paths: int, seed: int,
                   max_steps: int = 20_000) -> dict[str, float]:
    """Run ``env`` from ``reset(seed)`` until ``n_paths`` paths completed; the app's per-path Error %.

    ``act_fn(obs) -> action`` (already scaled for the env).  Returns mean / p95 / pass rate (< 1 %), the number
    of paths, the mean |a| and the steps/s of the rollout.
    """
    obs, _ = env.reset(seed=seed)
    errs: list[float] = []
    abs_a = 0.0
    n = 0
    t0 = time.perf_counter()
    while len(errs) < n_paths and n < max_steps:
        a = act_fn(obs)
        obs, _r, _te, _tr, info = env.step(a)
        errs.extend(e for _b, _pid, e, _n in info["path_done"])
        abs_a += float(np.abs(np.asarray(a, np.float64)[:, :2]).mean())
        n += 1
    dt = time.perf_counter() - t0
    e = np.asarray(errs[:n_paths], np.float64)
    nan = float("nan")
    return {
        "mean": float(e.mean()) if e.size else nan,
        "p95": float(np.percentile(e, 95)) if e.size else nan,
        "pass": float(np.mean(e < 1.0)) if e.size else nan,
        "paths": int(e.size), "abs_a": abs_a / max(n, 1), "steps_per_s": env.num_envs * n / max(dt, 1e-9),
    }


# ================================================================================================ trainer
class ChaseTrainer(Trainer):
    """Chase training loop over :class:`ChaseEnv` for pure / residual / gate action modes (module doc)."""

    def __init__(
        self,
        spec: EnvSpec,
        sac_cfg: SACConfig,
        train_cfg: ChaseTrainConfig,
        res_cfg: ResidualConfig | None = None,
        progress_fn: Callable[[dict[str, Any]], None] | None = None,
        env: ChaseEnv | None = None,
        eval_env: ChaseEnv | None = None,
        aux_cfg: AuxConfig | dict[str, Any] | None = None,
    ) -> None:
        if train_cfg.threads:
            torch.set_num_threads(int(train_cfg.threads))
        self.spec = spec
        self.rc = res_cfg or ResidualConfig()
        self.stage_profile = spec.profile_at(0)
        env = env or build_env(spec, spec.n_envs, self.stage_profile)
        eval_env = eval_env or build_env(spec, train_cfg.eval_envs, self.stage_profile)
        self.stage_index = 0
        super().__init__(env, eval_env, sac_cfg, train_cfg, progress_fn)
        self.tc: ChaseTrainConfig = train_cfg
        self.residual = spec.action_mode == "residual"
        if sac_cfg.actor_last_layer_zero_init:
            set_actor_init_std(self.agent, self.rc.init_std)
        self.buffer = PenalisedBuffer(self.buffer, self.rc.l2_penalty)
        self.collector = self._new_collector()
        self.best_eval_mean = float("inf")
        self.n_warm_updates = 0
        ac = aux_cfg if isinstance(aux_cfg, AuxConfig) else AuxConfig.from_dict(aux_cfg)
        self.aux: AuxTrainer | None = None                     # DA-2 forecast head (chase/rl/aux_head.py)
        if ac.enabled:
            self.aux = AuxTrainer(ac, self.agent, self.obs_dim, self.env.num_envs, self.device, train_cfg.seed)

    def _checkpoint(self, name: str) -> Path:
        extra: dict[str, Any] = {"normalizer": self.norm.state_dict(), "step": self.step}
        if self.aux is not None:
            extra["aux"] = self.aux.state_dict()
        path = self.log_dir / name
        self.agent.save(path, extra=extra)
        return path

    # ------------------------------------------------------------------------------------------ helpers
    def _new_collector(self):
        if self.spec.reward_mode == "aligned":
            return AlignedCollector(self.buffer, self.env.num_envs)
        return ProxyCollector(self.buffer, self.env.num_envs)

    def to_env_action(self, a: np.ndarray) -> np.ndarray:
        """Policy action in [-1, 1] -> env action (residual scale_mult shrinks the correction)."""
        if self.residual and self.rc.scale_mult != 1.0:
            a = a.copy()
            a[:, :2] *= self.rc.scale_mult
        return a

    def policy_act(self, obs: np.ndarray, deterministic: bool) -> np.ndarray:
        return self.agent.act(self.norm.normalize(obs), deterministic=deterministic)

    def _warm_action(self, B: int) -> np.ndarray:
        if self.tc.warm_mode == "uniform" or not self.residual:
            return self.rng.uniform(-1.0, 1.0, size=(B, self.act_dim)).astype(np.float32)
        a = self.rng.normal(0.0, self.rc.warm_noise, size=(B, self.act_dim)).astype(np.float32)
        return np.clip(a, -1.0, 1.0)

    # ------------------------------------------------------------------------------------------ eval
    def evaluate(self, n_paths: int | None = None, seed: int | None = None) -> dict[str, float]:  # type: ignore[override]
        """Deterministic policy on the eval env (frozen normaliser): per-path Error % mean / p95 / pass."""
        was_frozen = self.norm.frozen
        self.norm.freeze()
        try:
            r = evaluate_error(
                self.eval_env, lambda o: self.to_env_action(self.policy_act(o, True)),
                n_paths or self.tc.eval_paths, self.tc.eval_seed if seed is None else seed, self.tc.eval_max_steps,
            )
        finally:
            if not was_frozen:
                self.norm.unfreeze()
        return {f"eval_{k}": v for k, v in r.items()}

    def evaluate_base(self, n_paths: int | None = None, seed: int | None = None) -> dict[str, float]:
        """The base alone (a = 0) on the same eval env / seed: the residual's step-0 reference."""
        B = self.eval_env.num_envs
        r = evaluate_error(self.eval_env, lambda o: np.zeros((B, self.act_dim), np.float32),
                           n_paths or self.tc.eval_paths, self.tc.eval_seed if seed is None else seed,
                           self.tc.eval_max_steps)
        return {f"base_{k}": v for k, v in r.items()}

    # ------------------------------------------------------------------------------------------ train
    def _maybe_switch_stage(self) -> bool:
        prof = self.spec.profile_at(self.step)
        if prof == self.stage_profile:
            return False
        self.stage_profile = prof
        self.stage_index += 1
        self.env = build_env(self.spec, self.env.num_envs, prof)
        self.eval_env = build_env(self.spec, self.eval_env.num_envs, prof)
        self.collector = self._new_collector()
        if self.aux is not None:
            self.aux.reset()
        return True

    def train(self) -> dict[str, Any]:  # type: ignore[override]
        tc = self.tc
        B = self.env.num_envs
        t0 = time.time()
        obs, _ = self.env.reset(seed=tc.seed)
        self.norm.update(obs)
        update_debt = 0.0
        stats: dict[str, float] = {}
        train_errs: list[float] = []
        abs_a_acc, n_acc, flag_acc = 0.0, 0, 0.0
        next_eval, next_ckpt, next_log = tc.eval_every, tc.checkpoint_every, tc.log_every
        next_reset = self.spec.reset_every_steps or None
        stopped = None
        t_log = time.time()
        step_log = 0

        while self.step < tc.total_steps:
            warm = self.step < tc.warmup_steps
            if self._maybe_switch_stage():
                obs, _ = self.env.reset(seed=tc.seed + 7919 * self.stage_index)
                B = self.env.num_envs
            a = self._warm_action(B) if warm else self.policy_act(obs, False)
            if self.aux is not None:
                self.aux.observe(obs, self.env)  # twin sample + register obs for delayed labelling
            next_obs, _r, _term, _trunc, info = self.env.step(self.to_env_action(a))
            self.collector.on_step(obs, a, next_obs, info)
            self.norm.update(next_obs)
            train_errs.extend(e for _b, _pid, e, _n in info["path_done"])
            abs_a_acc += float(np.abs(a[:, :2]).mean())
            flag_acc += float((self.env.state.ex | self.env.state.ey).mean())
            n_acc += 1
            obs = next_obs
            self.step += B

            do_updates = len(self.buffer) >= tc.batch_size and (not warm or tc.warm_mode == "base" and self.residual)
            if do_updates:
                update_debt += tc.utd * B
                while update_debt >= 1.0:
                    batch = self.buffer.sample(tc.batch_size, self.device)
                    batch["obs"] = self._norm_t(batch["obs"])
                    batch["next_obs"] = self._norm_t(batch["next_obs"])
                    if warm:
                        stats = critic_update(self.agent, batch)
                        self.n_warm_updates += 1
                    else:
                        stats = self.agent.update(batch)
                    if self.aux is not None:
                        stats = {**stats, **self.aux.update(self._norm_t)}
                    update_debt -= 1.0

            if next_reset is not None and self.step >= next_reset:
                next_reset += self.spec.reset_every_steps
                obs, _ = self.env.reset()
                self.collector = self._new_collector()
                if self.aux is not None:
                    self.aux.reset()

            if self.step >= next_log:
                next_log += tc.log_every
                now = time.time()
                row = {
                    "step": self.step, "time": round(now - t0, 1),
                    "sps": round((self.step - step_log) / max(now - t_log, 1e-9), 1),
                    "warm": int(warm), "buffer": len(self.buffer),
                    "train_err_mean": float(np.mean(train_errs[-64:])) if train_errs else float("nan"),
                    "train_abs_a": abs_a_acc / max(n_acc, 1), "train_flag_frac": flag_acc / max(n_acc, 1),
                    "n_updates": self.agent.n_updates, **stats,
                }
                t_log, step_log = now, self.step
                abs_a_acc, n_acc, flag_acc = 0.0, 0, 0.0
                self._record(self.train_log, row, "train")
                if self.progress_fn:
                    self.progress_fn(row)
                if tc.wall_budget_s is not None and now - t0 > tc.wall_budget_s:
                    stopped = "wall_budget"
            if self.step >= next_eval or stopped:
                while next_eval <= self.step:
                    next_eval += tc.eval_every
                ev = {"step": self.step, "time": round(time.time() - t0, 1), "profile": self.stage_profile,
                      **self.evaluate()}
                self.eval_history.append(ev)
                self._record(self.eval_log, ev, "eval")
                if ev["eval_mean"] < self.best_eval_mean:
                    self.best_eval_mean = ev["eval_mean"]
                    self._checkpoint("best.pt")
                if self.progress_fn:
                    self.progress_fn(ev)
            if self.step >= next_ckpt:
                next_ckpt += tc.checkpoint_every
                self._checkpoint("latest.pt")
            if stopped:
                break

        self._checkpoint("latest.pt")
        if self.tb is not None:
            self.tb.flush()
        return {"steps": self.step, "wall_time": time.time() - t0, "eval_history": self.eval_history,
                "stopped": stopped, "n_updates": self.agent.n_updates, "n_warm_updates": self.n_warm_updates}

    def close(self) -> None:
        self.train_log.close()
        self.eval_log.close()
        if self.tb is not None:
            self.tb.close()


# ================================================================================================ registry
REGISTRY_FIELDS = (
    "run_id", "config_hash", "git_commit", "seed", "profile", "cell", "action_mode", "base", "steps",
    "eval_mean", "eval_p95", "eval_pass", "base_mean", "base_p95", "base_pass", "best_eval_mean", "wall_s",
    "sps", "status", "timestamp", "run_dir",
)


def config_hash(cfg: dict[str, Any], exclude: tuple[str, ...] = ("run",)) -> str:
    """Short sha256 of the resolved config (the ``run`` section — ids, dirs — excluded by default)."""
    c = {k: v for k, v in cfg.items() if k not in exclude}
    s = yaml.safe_dump(c, sort_keys=True, default_flow_style=False)
    return hashlib.sha256(s.encode()).hexdigest()[:10]


def git_commit(repo: str | Path | None = None) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True,
                             timeout=5, check=False)
        return out.stdout.strip() or "nogit"
    except (OSError, subprocess.SubprocessError):
        return "nogit"


def append_registry(path: str | Path, row: dict[str, Any]) -> None:
    """Append one row to the append-only run registry (header written once; fixed column order)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists() or p.stat().st_size == 0
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(REGISTRY_FIELDS), restval="", extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: _fmt(row.get(k, "")) for k in REGISTRY_FIELDS})


def _fmt(v: Any) -> Any:
    if isinstance(v, float):
        return f"{v:.4f}" if np.isfinite(v) else "nan"
    return v


def dump_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o: Any):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if hasattr(o, "__dataclass_fields__"):
        return asdict(o)
    return str(o)
