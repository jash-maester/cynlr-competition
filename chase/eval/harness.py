"""Unified grid evaluation: any mix of classical controllers, the oracle and trained SAC runs on the same cells
with common random numbers (EV-1, plans/06-evaluation.md; usage in ``NOTES_eval.md``).

Methods (:func:`parse_methods`)
    ``echo``, ``lead``, ``abg``, ``hedge`` ...  a classical controller through the classical grid evaluator
        (:func:`chase.classical.eval_grid.run_cell`: B = 1 twin, client-side in-flight guard, error budget) —
        exactly the machinery behind ``reports/classical.md``;
    ``env:<name>``  the same controller driven by ``ChaseEnv`` (``action_mode="controller"``; on a command clock
        the env's in-flight guard is on by default, as in deployment) — the loop a policy runs in, for
        apples-to-apples comparisons with SAC and for traces;
    ``oracle``      ``ChaseEnv`` residual mode around :func:`chase.envs.policies.oracle_base`, a = 0;
    ``sac:runs/<id>[,runs/<id2>,...]``  a trained run: its ``config.yaml`` rebuilds the env (features, base
        controller, residual scale) at the requested cell, ``latest.pt`` (or ``best.pt``) restores the actor and
        the frozen observation normaliser, actions are deterministic.  Each run also yields a ``base:`` row
        (a = 0 in the same env: the residual's own reference, the registry's ``base_mean``) unless disabled.

Common random numbers
    A cell is (profile, speed, size) and gets the seed ``seed + cell index`` (>= 100000).  ``ChaseEnv.reset(s)``
    seeds the twin with ``default_rng(s).integers(2**31)``; :func:`twin_seed` applies the same map and hands
    that value to ``run_cell``, so the B = 1 twins of both routes generate the same path sequence and path i
    of one method is path i of every other (checked in tests).  All methods send on the same command clock;
    the timing realisation still diverges slightly (the guard withholds sends, the env draws its own client
    compute delay per slot), so the pairing is on the paths, the dominant source of variance.

Per cell a :class:`chase.classical.eval_grid.CellResult` (per-path Error %, mean / p95 / pass rate with a
bootstrap CI, error budget, d-hat / true delay); env-route methods get the same budget from a per-tick recorder
installed on the env's twin (:class:`EnvRecorder`), which also yields the traces behind the figures.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from chase.classical import registry
from chase.classical.eval_grid import TICK_DTYPE, CellResult, _error_budget, _pred_of, bootstrap_ci, run_cell
from chase.eval.metrics import PASS_THRESHOLD
from chase.sim.core import MS

__all__ = [
    "REPO", "EnvRecorder", "MethodSpec", "build_env_method", "cell_seed", "load_results", "parse_methods",
    "run_env_cell", "run_grid", "run_method_cell", "save_results", "twin_seed",
]

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CELLS: tuple[tuple[int, float], ...] = ((100, 10.0), (200, 50.0), (300, 25.0), (500, 10.0), (500, 100.0))
DEFAULT_PROFILES: tuple[str, ...] = ("ideal", "nominal", "vm", "harsh", "ood")
EVAL_TICK_DTYPE = np.dtype(TICK_DTYPE.descr + [("t_us", np.int64)])
KINDS = ("grid", "env", "oracle", "sac", "sac_base")


# ================================================================================================ methods
@dataclass
class MethodSpec:
    """One evaluated method.  ``label`` is the row name, ``group`` joins seeds of one configuration."""

    label: str
    kind: str                       # grid | env | oracle | sac | sac_base
    ctrl: str | None = None         # registry name (grid / env)
    run_dir: str | None = None      # sac / sac_base
    ckpt: str = "latest"            # sac: checkpoint stem (latest | best)
    group: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown method kind {self.kind!r}; known: {KINDS}")
        if self.group is None:
            self.group = self.label

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_run_dir(token: str) -> Path:
    p = Path(token)
    for cand in (p, REPO / p, REPO / "runs" / token):
        if (cand / "config.yaml").exists():
            return cand.resolve()
    raise FileNotFoundError(f"run dir {token!r}: no config.yaml under {p}, {REPO / p} or runs/{token}")


def _cell_token(v) -> str:
    """``200`` -> ``"200"``, ``[200, 300]`` -> ``"200+300"`` (a list = sampled per env at every reset)."""
    if isinstance(v, (list, tuple)):
        return "+".join(_cell_token(x) for x in v)
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return str(v)


def _run_ident(run_dir: Path) -> tuple[str, int, str]:
    """(config tag, training seed, training cell ``<speed>x<size>``) of a run dir."""
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text()) or {}
    tag = str(cfg.get("run", {}).get("tag") or run_dir.name)
    seed = int(cfg.get("train", {}).get("seed", 0))
    env = cfg.get("env", {}) or {}
    cell = f"{_cell_token(env.get('speed', '?'))}x{_cell_token(env.get('size', '?'))}"
    return tag, seed, cell


def parse_methods(tokens, with_base: bool = True, ckpt: str = "latest") -> list[MethodSpec]:
    """``["echo", "env:lead", "oracle", "sac:runs/a,runs/b@best"]`` -> specs (see the module docstring).

    A SAC run is labelled ``sac:<tag>@<speed>x<size>/seed<seed>`` (tag, training cell and seed from its
    ``config.yaml``) and grouped as ``sac:<tag>@<speed>x<size>``: seeds of one (tag, training cell) form one
    group, runs of the same tag trained on different cells never merge.  Two methods with the same label (the
    same run listed twice, or two runs that agree on tag, cell and seed) raise ``ValueError`` — nothing is
    dropped silently."""
    specs: list[MethodSpec] = []
    for tok in tokens:
        tok = str(tok).strip()
        if tok == "oracle":
            specs.append(MethodSpec("oracle", "oracle"))
        elif tok.startswith("env:"):
            name = tok[4:]
            specs.append(MethodSpec(f"env:{name}", "env", ctrl=name))
        elif tok.startswith("sac:"):
            for part in tok[4:].split(","):
                part = part.strip()
                if not part:
                    continue
                ck = ckpt
                if "@" in part:
                    part, ck = part.rsplit("@", 1)
                rd = _resolve_run_dir(part)
                tag, seed, cell = _run_ident(rd)
                grp = f"{tag}@{cell}"
                specs.append(MethodSpec(f"sac:{grp}/seed{seed}", "sac", run_dir=str(rd), ckpt=ck, group=f"sac:{grp}"))
                if with_base:
                    specs.append(MethodSpec(f"base:{grp}/seed{seed}", "sac_base", run_dir=str(rd), ckpt=ck,
                                            group=f"base:{grp}"))
        else:
            if tok not in registry.BUILTIN and tok not in registry.LAZY:
                raise KeyError(f"unknown method {tok!r}; classical names: {sorted(registry.BUILTIN) + sorted(registry.LAZY)},"
                               f" or env:<name>, oracle, sac:<run dir>[,<run dir>...]")
            specs.append(MethodSpec(tok, "grid", ctrl=tok))
    seen: dict[str, MethodSpec] = {}
    for s in specs:
        if s.label in seen:
            o = seen[s.label]
            what = (f"run {s.run_dir} is listed twice" if s.run_dir and s.run_dir == o.run_dir
                    else f"{o.run_dir or o.label} and {s.run_dir or s.label} would share it")
            raise ValueError(f"method label {s.label!r} collides: {what}; results would be dropped or merged")
        seen[s.label] = s
    return specs


# ================================================================================================ seeds
def cell_seed(seed: int, cell_index: int) -> int:
    return int(seed) + int(cell_index)


def twin_seed(env_seed: int) -> int:
    """The twin seed ``ChaseEnv.reset(env_seed)`` derives (its first ``default_rng(env_seed)`` draw)."""
    return int(np.random.default_rng(int(env_seed)).integers(0, 2**31))


# ================================================================================================ env route
def _tuned(tuned) -> dict | None:
    if tuned is None or tuned is False:
        return None
    if tuned is True:
        return registry.load_tuned() or None
    if isinstance(tuned, dict):
        return tuned
    return registry.load_tuned(tuned) or None


def build_env_method(spec: MethodSpec, profile: str, speed: int, size: float, command_clock_ms: float | None,
                     tuned=True, threads: int | None = 1, max_inflight: int = 1, guard_source: str | None = None):
    """``(env, act_fn, base_controller)`` for an env-route method at one cell (B = 1).

    ``guard_source`` overrides ChaseEnv's ``guard_inflight_source`` ('controller' | 'auto' | 'ack'; None = the
    env default / the run's config) — where the in-flight guard takes its count of unacknowledged commands.

    ``act_fn(obs) -> action`` already scaled for the env (None in controller mode); ``base_controller`` is the
    env's single classical controller when there is one (diagnostics: d-hat, horizon, own estimate).
    """
    from chase.envs.chase_env import ChaseEnv

    if spec.kind == "env":
        name, tn = spec.ctrl, _tuned(tuned)
        gkw = {"guard_inflight_source": guard_source} if guard_source else {}
        env = ChaseEnv(n_envs=1, profile=profile, speed=int(speed), size=float(size), action_mode="controller",
                       command_clock_ms=command_clock_ms, max_inflight=int(max_inflight),
                       controllers=lambda: registry.make(name, profile=profile, tuned=tn), **gkw)
        return env, None, env.bank.controllers[0]
    if spec.kind == "oracle":
        from chase.envs.policies import oracle_base

        env = ChaseEnv(n_envs=1, profile=profile, speed=int(speed), size=float(size), action_mode="residual",
                       command_clock_ms=command_clock_ms, max_inflight=int(max_inflight), base_fn=oracle_base)
        return env, (lambda obs: np.zeros((1, env.act_dim), np.float32)), None
    if spec.kind in ("sac", "sac_base"):
        import torch

        from chase.rl.normalizer import RunningNormalizer
        from chase.rl.residual import EnvSpec, build_env
        from chase.rl.sac import SAC

        if threads:
            torch.set_num_threads(int(threads))
        rd = Path(spec.run_dir)
        cfg = yaml.safe_load((rd / "config.yaml").read_text())
        es = EnvSpec.from_dict(cfg["env"])
        es.profile, es.curriculum, es.speed, es.size, es.n_envs = profile, None, int(speed), float(size), 1
        # Evaluate exactly the requested cell and profile: drop the run's training-time cell/profile mixing,
        # otherwise ResetRandomiser re-samples both on reset and overrides the cell being evaluated.
        es.cells, es.cell_weights, es.profile_mix = None, None, None
        es.command_clock_ms = command_clock_ms
        es.env_kw = {**es.env_kw, "max_inflight": int(max_inflight)}  # guard: default on on a command clock
        if guard_source:
            es.env_kw["guard_inflight_source"] = guard_source
        env = build_env(es, 1, profile)
        base = env.bank.controllers[0] if env.bank is not None else None
        if spec.kind == "sac_base":
            return env, (lambda obs: np.zeros((1, env.act_dim), np.float32)), base
        agent, extra = SAC.from_checkpoint(rd / f"{spec.ckpt}.pt", "cpu")
        if agent.obs_dim != env.obs_dim:
            raise ValueError(f"{rd.name}: checkpoint obs_dim {agent.obs_dim} != env obs_dim {env.obs_dim}")
        norm = RunningNormalizer((env.obs_dim,))
        if extra.get("normalizer") is not None:
            norm.load_state_dict(extra["normalizer"])
        norm.freeze()
        scale_mult = 1.0
        if es.action_mode == "residual":
            scale_mult = float((cfg.get("residual") or {}).get("scale_mult", 1.0))

        def act(obs):
            a = agent.act(norm.normalize(obs), deterministic=True).reshape(1, -1).astype(np.float32)
            if scale_mult != 1.0:
                a = a.copy()
                a[:, :2] *= scale_mult
            return a

        return env, act, base
    raise ValueError(f"{spec.kind!r} is not an env-route method")


class EnvRecorder:
    """Per-tick / per-command ground truth from a B = 1 ``ChaseEnv`` (installed on the instance, nothing in
    ``chase/envs`` or ``chase/sim`` is modified): the rows :func:`chase.classical.eval_grid._error_budget`
    needs (true green / blue / flag / active command per scored UI tick), every sent command with the
    controller's own estimate, and the apply time of every command (true delay).  ``install`` before ``reset``."""

    def __init__(self, env, base_controller=None) -> None:
        if env.num_envs != 1:
            raise ValueError("EnvRecorder needs a B = 1 env (common random numbers with the classical grid)")
        self.env = env
        self.ctrl = base_controller
        self.rows: list[tuple] = []
        self.cmds: dict[int, tuple[int, int]] = {}
        self.preds: dict[int, tuple[float, float]] = {}
        self.t_send: dict[int, int] = {}
        self.applies: list[tuple[int, int]] = []      # (seq, t_apply_us)
        self.d_hats: list[float] = []
        self.horizons: list[float] = []
        self.step_rows: list[tuple] = []              # trace: (t_now, pkt_gx, pkt_gy, t_send, cmd_x, cmd_y, seq, d_hat)
        self.trace = False
        self._pending_step: tuple | None = None

    # -- hooks ---------------------------------------------------------------------------------------------
    def install(self) -> EnvRecorder:
        backend = self.env.backend
        rec = self
        orig_reset, orig_send, orig_drain = backend.reset, backend.send_position, backend.drain

        def reset(seed, speed, size):
            tw = orig_reset(seed, speed, size)
            rec._hook_twin(tw)
            return tw

        def send_position(x, y, t_send_us, mask=None):
            if mask is not None and not np.asarray(mask, bool).reshape(-1)[0]:
                return orig_send(x, y, t_send_us, mask=mask)  # nothing sent (B = 1)
            seq = orig_send(x, y, t_send_us)
            s = int(np.asarray(seq).reshape(-1)[0])
            rec.cmds[s] = (int(np.asarray(x).reshape(-1)[0]), int(np.asarray(y).reshape(-1)[0]))
            rec.t_send[s] = int(np.asarray(t_send_us).reshape(-1)[0])
            d_hat = float("nan")
            if rec.ctrl is not None:
                rec.preds[s] = _pred_of(rec.ctrl)
                last = getattr(rec.ctrl, "last", None)
                if isinstance(last, dict) and "horizon_ms" in last:
                    rec.horizons.append(float(last["horizon_ms"]))
                d = getattr(rec.ctrl, "delay", None)
                if d is not None and hasattr(d, "d_hat_ms"):
                    d_hat = float(d.d_hat_ms)
                    rec.d_hats.append(d_hat)
            if rec.trace and rec._pending_step is not None:
                t_now, gx, gy = rec._pending_step
                rec.step_rows.append((t_now, gx, gy, rec.t_send[s], *rec.cmds[s], s, d_hat))
                rec._pending_step = None
            return seq

        def drain():
            ticks, applies = orig_drain()
            for a in applies:
                for r in a:
                    rec.applies.append((int(r["seq"]), int(r["t_apply_us"])))
            return ticks, applies

        backend.reset, backend.send_position, backend.drain = reset, send_position, drain
        return self

    def _hook_twin(self, tw) -> None:
        rec = self
        orig = tw._ui_tick

        def ui_tick(e):
            pid0 = tw.path_id[e].copy()
            tk0 = tw.ticks[e].copy()
            t_tick = tw.t_ui[e].copy()
            orig(e)
            for i, b in enumerate(e):
                if tw.path_id[b] == pid0[i] and tw.ticks[b] > tk0[i]:
                    rec.rows.append((int(tw.path_id[b]), int(tw.ticks[b]), int(tw.idx[b] - 1), int(tw.plen[b]),
                                     int(tw.green_pos[b, 0]), int(tw.green_pos[b, 1]), int(tw.blue_pos[b, 0]),
                                     int(tw.blue_pos[b, 1]), bool(tw.ex[b] | tw.ey[b]),
                                     int(getattr(tw, "active_seq", np.full(tw.B, -1))[b]), int(t_tick[i])))

        tw._ui_tick = ui_tick

    def before_step(self) -> None:
        """Call before ``env.step`` when tracing: remembers the stale packet green the client acts on."""
        st = self.env.state
        self._pending_step = (int(st.t_now[0]), int(st.green[0, 0]), int(st.green[0, 1]))

    # -- results -------------------------------------------------------------------------------------------
    def tick_rows(self, last_path_id: int | None = None) -> np.ndarray:
        rows = np.array(self.rows, EVAL_TICK_DTYPE) if self.rows else np.empty(0, EVAL_TICK_DTYPE)
        if last_path_id is not None:
            rows = rows[rows["path_id"] <= last_path_id]
        return rows

    def d_true_ms(self) -> np.ndarray:
        return np.array([(t_apply - self.t_send[s]) / MS for s, t_apply in self.applies if s in self.t_send], float)

    def trace_dict(self, last_path_id: int | None = None) -> dict[str, Any]:
        """Arrays for the figures: ``ticks`` (structured, + ``err_tol``), ``steps`` (structured) and ``applies``."""
        tw = self.env.backend.twin
        rows = self.tick_rows(last_path_id)
        two_t = 2.0 * float(tw.T[0])
        offset = int(tw.sg[0]) - tw.sb
        gx, gy = rows["gx"].astype(float), rows["gy"].astype(float)
        ex = np.abs(gx - rows["bx"] + offset) / max(two_t, 1e-9)
        ey = np.abs(gy - rows["by"] + offset) / max(two_t, 1e-9)
        step_dt = np.dtype([("t_now", np.int64), ("pkt_gx", np.int32), ("pkt_gy", np.int32), ("t_send", np.int64),
                            ("cmd_x", np.int32), ("cmd_y", np.int32), ("seq", np.int64), ("d_hat_ms", np.float64)])
        steps = np.array(self.step_rows, step_dt) if self.step_rows else np.empty(0, step_dt)
        app_dt = np.dtype([("seq", np.int64), ("t_send", np.int64), ("t_apply", np.int64), ("d_ms", np.float64)])
        app = [(s, self.t_send[s], ta, (ta - self.t_send[s]) / MS) for s, ta in self.applies if s in self.t_send]
        applies = np.array(app, app_dt) if app else np.empty(0, app_dt)
        return {"ticks": rows, "err_tol_x": ex, "err_tol_y": ey, "err_tol": np.maximum(ex, ey), "steps": steps,
                "applies": applies, "two_t": two_t, "offset": offset, "sg": int(tw.sg[0]), "sb": int(tw.sb)}


def run_env_cell(spec: MethodSpec, profile: str, speed: int, size: float, n_paths: int = 32, seed: int = 100_000,
                 command_clock_ms: float | None = 5.5, tuned=True, junction_ticks: int = 5,
                 transient_ticks: int = 20, max_steps: int = 2_000_000, trace: bool = False,
                 threads: int | None = 1, max_inflight: int = 1,
                 guard_source: str | None = None) -> CellResult | tuple[CellResult, dict[str, Any]]:
    """One env-route method on one cell: ``ChaseEnv(B = 1).reset(seed)`` until ``n_paths`` paths completed.

    Returns a :class:`CellResult` like :func:`chase.classical.eval_grid.run_cell` (``n_skipped`` = sends the
    env's in-flight guard withheld; ``extra`` adds the withheld fraction and the app's ground-truth command
    backlog mean / max); with ``trace=True`` also the :meth:`EnvRecorder.trace_dict` arrays.
    """
    env, act, base = build_env_method(spec, profile, speed, size, command_clock_ms, tuned=tuned, threads=threads,
                                      max_inflight=max_inflight, guard_source=guard_source)
    rec = EnvRecorder(env, base).install()
    rec.trace = trace
    t0 = time.perf_counter()
    obs, _ = env.reset(seed=int(seed))
    done: list[tuple] = []
    n = 0
    backlog_sum, backlog_max = 0, 0
    while len(done) < n_paths and n < max_steps:
        if trace:
            rec.before_step()
        a = None if act is None else act(obs)
        obs, _r, _te, _tr, info = env.step(a)
        done.extend(info["path_done"])
        bl = int(info["backlog"][0])
        backlog_sum += bl
        backlog_max = max(backlog_max, bl)
        n += 1
    secs = time.perf_counter() - t0
    done = done[:n_paths]
    errs = np.array([e for _b, _pid, e, _n in done], float)
    last_pid = int(done[-1][1]) if done else -1
    tw = env.backend.twin
    rows = rec.tick_rows(last_pid)
    two_t = 2.0 * float(tw.T[0])
    junction_share, transient_share, shares, n_flag, n_ticks = _error_budget(
        rows, rec.preds, rec.cmds, two_t, int(tw.sg[0]) - tw.sb, bool(tw.tp["strict_cmp"][0]), tw.box_lo[0],
        tw.box_hi[0], junction_ticks, transient_ticks)
    passed = (errs < PASS_THRESHOLD).astype(float)
    lo, hi = bootstrap_ci(passed, seed=seed)
    diag: dict[str, float] = {}
    if base is not None:
        try:
            diag = {k: float(v) for k, v in base.diagnostics().items()
                    if isinstance(v, (int, float, np.integer, np.floating))}
        except (AttributeError, TypeError, KeyError):  # pragma: no cover - foreign controllers
            diag = {}
    d_true = rec.d_true_ms()
    res = CellResult(
        name=spec.label, profile=profile, speed=int(speed), size=float(size), command_clock_ms=command_clock_ms,
        n_paths=int(errs.size), errors=errs.tolist(),
        mean=float(errs.mean()) if errs.size else float("nan"),
        p95=float(np.percentile(errs, 95)) if errs.size else float("nan"),
        pass_rate=float(passed.mean()) if errs.size else float("nan"), ci_lo=lo, ci_hi=hi,
        n_ticks=n_ticks, n_flagged=n_flag, junction_share=junction_share, transient_share=transient_share,
        budget=shares,
        horizon_ms=float(np.mean(rec.horizons)) if rec.horizons else float("nan"),
        d_hat_ms=float(np.mean(rec.d_hats)) if rec.d_hats else float("nan"),
        d_true_ms=float(d_true.mean()) if d_true.size else float("nan"),
        n_junctions_detected=int(diag.get("n_junctions", 0)), n_skipped=int(env.n_withheld.sum()), seconds=secs,
        extra={"n_steps": n, "seed": int(seed), "twin_seed": twin_seed(seed), "kind": spec.kind,
               "run_dir": spec.run_dir or "", "ckpt": spec.ckpt if spec.kind == "sac" else "", "group": spec.group,
               "inflight_guard": bool(env.guard_on), "withheld_frac": float(env.n_withheld.sum()) / max(n, 1),
               "backlog_mean": backlog_sum / max(n, 1), "backlog_max": backlog_max, **diag},
    )
    if trace:
        return res, rec.trace_dict(last_pid)
    return res


# ================================================================================================ dispatch
def run_method_cell(spec: MethodSpec, profile: str, speed: int, size: float, n_paths: int = 32,
                    seed: int = 100_000, command_clock_ms: float | None = 5.5, tuned=True, max_inflight: int = 1,
                    junction_ticks: int = 5, transient_ticks: int = 20, threads: int | None = 1,
                    guard_source: str | None = None) -> CellResult:
    """One method on one cell; ``seed`` is the cell's env seed (the grid route gets :func:`twin_seed` of it)."""
    if spec.kind == "grid":
        r = run_cell(spec.ctrl, profile, int(speed), float(size), n_paths=n_paths, seed=twin_seed(seed),
                     command_clock_ms=command_clock_ms, max_inflight=max_inflight, tuned=_tuned(tuned),
                     junction_ticks=junction_ticks, transient_ticks=transient_ticks)
        r.name = spec.label
        r.extra.update({"seed": int(seed), "twin_seed": twin_seed(seed), "kind": "grid", "run_dir": "", "ckpt": "",
                        "group": spec.group})
        return r
    return run_env_cell(spec, profile, speed, size, n_paths=n_paths, seed=seed, command_clock_ms=command_clock_ms,
                        tuned=tuned, junction_ticks=junction_ticks, transient_ticks=transient_ticks, threads=threads,
                        max_inflight=max_inflight, guard_source=guard_source)


def _job(args: tuple) -> dict:
    spec_d, profile, speed, size, kw = args
    return run_method_cell(MethodSpec(**spec_d), profile, speed, size, **kw).to_dict()


def run_grid(specs: list[MethodSpec], profiles, cells, n_paths: int = 32, seed: int = 100_000,
             command_clock_ms: float | None = 5.5, workers: int = 1, progress=None, **kw) -> list[CellResult]:
    """All methods x profiles x cells; cell seeds ``seed + cell index`` (the same for every method and profile).
    ``workers > 1`` runs the jobs in a process pool (each job pins torch to one thread)."""
    jobs = []
    for profile in profiles:
        for ci, (speed, size) in enumerate(cells):
            for s in specs:
                jobs.append((s.to_dict(), profile, int(speed), float(size),
                             dict(n_paths=n_paths, seed=cell_seed(seed, ci), command_clock_ms=command_clock_ms, **kw)))
    out: list[CellResult] = []
    if workers <= 1:
        for j in jobs:
            d = _job(j)
            out.append(CellResult(**d))
            if progress:
                progress(out[-1])
        return out
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for d in ex.map(_job, jobs, chunksize=1):
            out.append(CellResult(**d))
            if progress:
                progress(out[-1])
    return out


# ================================================================================================ persistence
def save_results(path: str | Path, results: list[CellResult], meta: dict[str, Any] | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"meta": meta or {}, "results": [r.to_dict() for r in results]}, indent=1), encoding="utf-8")
    return p


def load_results(path: str | Path) -> tuple[dict[str, Any], list[CellResult]]:
    d = json.loads(Path(path).read_text())
    if isinstance(d, list):  # a plain eval_classical.py dump
        return {}, [CellResult(**r) for r in d]
    return d.get("meta", {}), [CellResult(**r) for r in d["results"]]


def group_of(r: CellResult) -> str:
    return str(r.extra.get("group") or r.name)


def kind_of(r: CellResult) -> str:
    return str(r.extra.get("kind") or "grid")


@dataclass
class Cell:
    profile: str
    speed: int
    size: float
    rows: list[CellResult] = field(default_factory=list)

    @property
    def key(self) -> tuple[str, int, float]:
        return (self.profile, self.speed, self.size)


def by_cell(results: list[CellResult], profile: str | None = None) -> list[Cell]:
    cells: dict[tuple, Cell] = {}
    for r in results:
        if profile is not None and r.profile != profile:
            continue
        c = cells.setdefault((r.profile, r.speed, r.size), Cell(r.profile, r.speed, r.size))
        c.rows.append(r)
    order = {p: i for i, p in enumerate(DEFAULT_PROFILES)}
    return sorted(cells.values(), key=lambda c: (order.get(c.profile, 99), c.speed, c.size))


# ================================================================================================ tables
def _fmt_pct(v: float) -> str:
    return "-" if not np.isfinite(v) else f"{v:.2f}"


def headline_table(results: list[CellResult], profile: str = "nominal") -> str:
    """One row per cell of ``profile``: best classical (grid route) vs every SAC group (mean ± std across seeds,
    with its base group) vs the oracle.  Entries: ``mean % (pass %)``."""
    from chase.eval.metrics import seed_group

    cells = by_cell(results, profile)
    if not cells:
        return f"(no results for profile {profile!r})\n"
    groups: list[str] = []
    for c in cells:
        for r in c.rows:
            g = group_of(r)
            if kind_of(r) in ("sac", "sac_base", "env") and g not in groups:
                groups.append(g)
    sac_groups = [g for g in groups if g.startswith("sac:")]
    ordered: list[str] = []
    for g in sac_groups:  # each SAC group followed by its base group
        ordered.append(g)
        b = "base:" + g[4:]
        if b in groups:
            ordered.append(b)
    ordered += [g for g in groups if g not in ordered]
    has_oracle = any(kind_of(r) == "oracle" for c in cells for r in c.rows)
    hdr = ["speed", "size", "best classical"] + ordered + (["oracle"] if has_oracle else [])
    lines = [f"Profile **{profile}**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.\n",
             "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for c in cells:
        row = [str(c.speed), f"{c.size:g}"]
        grid = [r for r in c.rows if kind_of(r) == "grid" and np.isfinite(r.mean)]
        if grid:
            b = min(grid, key=lambda r: r.mean)
            row.append(f"**{b.name}** {b.mean:.2f} ({100 * b.pass_rate:.0f})")
        else:
            row.append("-")
        for g in ordered:
            rs = [r for r in c.rows if group_of(r) == g]
            if not rs:
                row.append("-")
                continue
            if len(rs) == 1:
                r = rs[0]
                row.append(f"{_fmt_pct(r.mean)} ({100 * r.pass_rate:.0f})")
            else:
                s = seed_group([r.mean for r in rs], [r.pass_rate for r in rs])
                row.append(f"{s['mean']:.2f} ± {s['mean_std']:.2f} ({100 * s['pass_rate']:.0f} ± "
                           f"{100 * s['pass_std']:.0f}) [{s['k']} seeds]")
        if has_oracle:
            o = [r for r in c.rows if kind_of(r) == "oracle"]
            row.append(f"{_fmt_pct(o[0].mean)} ({100 * o[0].pass_rate:.0f})" if o else "-")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def paired_table(results: list[CellResult], baseline: str, n_boot: int = 2000) -> str:
    """Paired bootstrap differences ``method - baseline`` per cell (mean Error % in points, pass rate in points)."""
    from chase.eval.metrics import paired_bootstrap_diff

    hdr = ["profile", "speed", "size", "method", "n", "Δ mean % [95 % CI]", "Δ pass % [95 % CI]", "win %"]
    lines = [f"Baseline: **{baseline}** (paired over path index; negative Δ mean / positive Δ pass = better).\n",
             "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    n_rows = 0
    for c in by_cell(results):
        base = [r for r in c.rows if r.name == baseline]
        if not base:
            continue
        for r in c.rows:
            if r.name == baseline:
                continue
            d = paired_bootstrap_diff(base[0].errors, r.errors, n_boot=n_boot)
            if d["n"] < 2:
                continue
            n_rows += 1
            lines.append("| " + " | ".join([
                c.profile, str(c.speed), f"{c.size:g}", r.name, str(d["n"]),
                f"{d['d_mean']:+.2f} [{d['d_mean_ci'][0]:+.2f}, {d['d_mean_ci'][1]:+.2f}]",
                f"{100 * d['d_pass']:+.0f} [{100 * d['d_pass_ci'][0]:+.0f}, {100 * d['d_pass_ci'][1]:+.0f}]",
                f"{100 * d['win_rate']:.0f}"]) + " |")
    if n_rows == 0:
        return f"(no rows to pair against {baseline!r})\n"
    return "\n".join(lines) + "\n"
