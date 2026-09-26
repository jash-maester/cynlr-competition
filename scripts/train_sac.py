"""Train SAC (pure / residual / gate / blend) on ChaseEnv from a YAML config, with CLI overrides.

    uv run python scripts/train_sac.py --config configs/sac_residual.yaml --dry-run
    uv run python scripts/train_sac.py --config configs/sac_residual.yaml --seed 0 --steps 1000000
    uv run python scripts/train_sac.py --config configs/sac_residual.yaml --speed 100 --size 10 --set residual.l2_penalty=0.01
    nohup uv run python scripts/train_sac.py --config configs/sac_pure.yaml --seed 0 > runs/pure.log 2>&1 &

The config is ``configs/sac_default.yaml`` deep-merged with ``--config``; ``--set section.key=value`` (YAML-typed,
repeatable) and the shortcuts (``--seed --steps --profile --speed --size --base --action-mode --threads``) override
it.  Outputs in ``runs/<run_id>/``: ``config.yaml`` (resolved), ``meta.json``, ``train.csv``, ``eval.csv``
(per-path Error % of the deterministic policy on held-out seeds >= 100000: ``eval_mean / eval_p95 / eval_pass``),
TensorBoard events, ``best.pt`` / ``latest.pt``, ``actor_scripted.pt``, ``summary.json``; one row is appended to
``runs/registry.csv`` at the end (``status`` = finished | wall_budget | failed).  ``--dry-run`` = 200 steps, tiny
eval, run dir under ``runs/dryrun/``, no registry row.
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from chase.rl.aux_head import AuxConfig
from chase.rl.residual import (
    ChaseTrainConfig,
    ChaseTrainer,
    EnvSpec,
    ResidualConfig,
    append_registry,
    build_env,
    config_hash,
    dump_json,
    evaluate_error,
    git_commit,
)
from chase.rl.sac import SACConfig
from chase.rl.utils import benchmark_actor_latency, load_config


def _now() -> str:
    return dt.datetime.now(tz=dt.UTC).astimezone().isoformat(timespec="seconds")


def _set(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/sac_residual.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override section.key (YAML value)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--steps", type=int, help="train.total_steps")
    ap.add_argument("--profile")
    ap.add_argument("--speed", type=int)
    ap.add_argument("--size", type=float)
    ap.add_argument("--base", help="env.base (residual base controller)")
    ap.add_argument("--action-mode", choices=["pure", "residual", "gate", "blend"])
    ap.add_argument("--threads", type=int)
    ap.add_argument("--wall-budget", type=float, help="seconds; stop (with a final eval) when exceeded")
    ap.add_argument("--run-id")
    ap.add_argument("--tag")
    ap.add_argument("--dry-run", action="store_true", help="200 steps, tiny eval, no registry row")
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def resolve_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(args.config)
    for kv in args.set:
        k, _, v = kv.partition("=")
        _set(cfg, k.strip(), yaml.safe_load(v))
    short = {"seed": "train.seed", "steps": "train.total_steps", "profile": "env.profile", "speed": "env.speed",
             "size": "env.size", "base": "env.base", "action_mode": "env.action_mode", "threads": "train.threads",
             "wall_budget": "train.wall_budget_s", "run_id": "run.run_id", "tag": "run.tag"}
    for a, key in short.items():
        v = getattr(args, a)
        if v is not None:
            _set(cfg, key, v)
    if args.size is not None and float(args.size).is_integer():
        cfg["env"]["size"] = int(args.size)
    cfg["train"]["n_envs"] = cfg["env"]["n_envs"]
    if args.dry_run:
        cfg["train"].update({"total_steps": 200, "warmup_steps": 64, "eval_every": 100, "eval_paths": 2,
                             "final_eval_paths": 2, "eval_envs": 2, "checkpoint_every": 100, "log_every": 32,
                             "tensorboard": False, "eval_max_steps": 2000})
        cfg["env"]["n_envs"] = cfg["train"]["n_envs"] = 4
        cfg["run"]["run_dir"] = str(Path(cfg["run"].get("run_dir", "runs")) / "dryrun")
    return cfg


def _cell(cfg: dict[str, Any]) -> str:
    if cfg["env"].get("cells"):
        return "mix"
    sp, sz = cfg["env"]["speed"], cfg["env"]["size"]
    f = lambda v: "x".join(str(x) for x in v) if isinstance(v, list) else str(v)
    return f"{f(sp)},{f(sz)}"


def _gate(row: dict[str, Any], p: str) -> str:
    """Blend-gate log suffix: mean g overall / in jpf's window / outside ('' without a gate)."""
    if f"{p}g_mean" not in row:
        return ""
    return (f"  g {row[f'{p}g_mean']:.3f} (win {row[f'{p}g_in_win']:.3f} / out {row[f'{p}g_out_win']:.3f},"
            f" win {100 * row[f'{p}win_frac']:.1f} %)")


def make_run_id(cfg: dict[str, Any], h: str) -> str:
    e, t = cfg["env"], cfg["train"]
    prof = "pmix" if e.get("profile_mix") else "curr" if e.get("curriculum") else e["profile"]
    cell = _cell(cfg).replace(",", "z")
    return f"{cfg['run'].get('tag', 'sac')}_{prof}_s{cell}_seed{t['seed']}_{h[:6]}"


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = resolve_config(args)
    h = config_hash(cfg)
    run_id = cfg["run"].get("run_id") or make_run_id(cfg, h)
    run_dir = Path(cfg["run"].get("run_dir", "runs")) / run_id
    if args.dry_run and run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg["run"]["run_id"], cfg["train"]["log_dir"] = run_id, str(run_dir)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    commit = git_commit(REPO)
    log = (lambda *a, **k: None) if args.quiet else (lambda *a, **k: print(*a, **k, flush=True))

    spec = EnvSpec.from_dict(cfg["env"])
    sc = SACConfig.from_dict(cfg["sac"])
    tc = ChaseTrainConfig.from_dict(cfg["train"])
    rc = ResidualConfig.from_dict(cfg.get("residual"))
    ac = AuxConfig.from_dict(cfg.get("aux"))            # DA-2 forecast head (off unless aux.enabled)
    meta = {"run_id": run_id, "config_hash": h, "git_commit": commit, "seed": tc.seed, "profile": spec.profile_at(0),
            "cell": _cell(cfg), "action_mode": spec.action_mode, "base": spec.base if spec.uses_base
            else "", "started": _now(), "argv": sys.argv[1:],
            "torch": torch.__version__, "dry_run": args.dry_run}
    dump_json(run_dir / "meta.json", meta)
    log(f"[run] {run_id}  hash={h}  commit={commit}  dir={run_dir}")
    log(f"[env] {spec.action_mode} base={spec.base if spec.uses_base else '-'} profile={meta['profile']}"
        f" cell=({meta['cell']}) clock={spec.command_clock_ms} ms reward={spec.reward_mode} n_step={tc.n_step}"
        f" B={spec.n_envs} delay_features={'on' if spec.delay_features else 'off'}"
        f" aux={'on ' + str(ac.horizons) if ac.enabled else 'off'}")

    # --- env throughput at B (base alone, a = 0): the per-command Python controller cost
    if tc.threads:
        torch.set_num_threads(int(tc.threads))
    bench_env = build_env(spec, spec.n_envs)
    zeros = np.zeros((spec.n_envs, bench_env.act_dim), np.float32)
    bench = evaluate_error(bench_env, lambda o: zeros,
                           n_paths=10**9, seed=tc.seed + 500, max_steps=200 if not args.dry_run else 20)
    log(f"[env] obs_dim={bench_env.obs_dim} act_dim={bench_env.act_dim} (extras {bench_env.features.dim}: {bench_env.features.feature_names()[:4]}...)"
        f"  env-only {bench['steps_per_s']:,.0f} steps/s at B={spec.n_envs}")
    del bench_env

    def progress(row: dict[str, Any]) -> None:
        if "eval_mean" in row:
            log(f"[eval ] step {row['step']:8d}  t={row['time']:7.0f}s  Error% mean {row['eval_mean']:6.2f}  "
                f"p95 {row['eval_p95']:6.2f}  pass {100 * row['eval_pass']:5.1f} %  |a| {row['eval_abs_a']:.3f}  "
                f"({row['eval_paths']} paths){_gate(row, 'eval_')}")
        elif "sps" in row and row["step"] % (tc.log_every * 5) == 0:
            aux = f"  aux {row['aux_loss']:.4f}" if "aux_loss" in row else ""
            log(f"[train] step {row['step']:8d}  t={row['time']:7.0f}s  {row['sps']:6.0f} steps/s  warm={row['warm']}"
                f"  train_err {row['train_err_mean']:6.2f}  |a| {row['train_abs_a']:.3f}  "
                f"alpha {row.get('alpha', float('nan')):.4f}  q {row.get('q1_mean', float('nan')):.3f}{aux}"
                f"{_gate(row, 'train_')}")

    trainer = ChaseTrainer(spec, sc, tc, rc, progress_fn=progress, aux_cfg=ac)
    summary: dict[str, Any] = {"meta": meta, "env_only_sps": bench["steps_per_s"]}
    status = "failed"
    t0 = time.time()
    try:
        if spec.uses_base:
            base = trainer.evaluate_base()
            summary["base_eval"] = base
            log(f"[base ] {spec.base}: Error% mean {base['base_mean']:.2f}  p95 {base['base_p95']:.2f}  "
                f"pass {100 * base['base_pass']:.1f} %  ({base['base_paths']} paths, eval seed {tc.eval_seed})")
        res = trainer.train()
        final = trainer.evaluate(n_paths=tc.final_eval_paths, seed=tc.eval_seed + 1)
        summary.update({"train": {k: v for k, v in res.items() if k != "eval_history"}, "final_eval": final,
                        "best_eval_mean": trainer.best_eval_mean, "eval_history": res["eval_history"]})
        if spec.uses_base:
            summary["base_eval_final_seed"] = trainer.evaluate_base(n_paths=tc.final_eval_paths, seed=tc.eval_seed + 1)
            b = summary["base_eval_final_seed"]
            log(f"[base ] final seed: mean {b['base_mean']:.2f}  p95 {b['base_p95']:.2f}  pass {100 * b['base_pass']:.1f} %")
        log(f"[final] Error% mean {final['eval_mean']:.2f}  p95 {final['eval_p95']:.2f}  "
            f"pass {100 * final['eval_pass']:.1f} %  ({final['eval_paths']} paths, seed {tc.eval_seed + 1});  "
            f"best periodic mean {trainer.best_eval_mean:.2f};  {res['steps']} steps in {res['wall_time']:.0f} s "
            f"({res['steps'] / max(res['wall_time'], 1e-9):.0f} steps/s incl. updates)")
        out = run_dir / "actor_scripted.pt"
        trainer.agent.export_torchscript(out, trainer.norm)
        lat = benchmark_actor_latency(torch.jit.load(str(out)), trainer.obs_dim, n_iter=500, n_warmup=50)
        summary["actor_latency_ms"] = lat
        log(f"[export] {out.name}: single-obs CPU latency mean {lat['mean_ms']:.3f} ms p95 {lat['p95_ms']:.3f} ms")
        status = res["stopped"] or "finished"
    except Exception:  # noqa: BLE001 - a failed run still leaves a registry row + traceback
        summary["error"] = traceback.format_exc()
        log(summary["error"])
    finally:
        trainer.close()
        wall = time.time() - t0
        summary["wall_s"] = wall
        summary["status"] = status
        dump_json(run_dir / "summary.json", summary)
        if not args.dry_run:
            final = summary.get("final_eval", {})
            base = summary.get("base_eval", {})
            tr = summary.get("train", {})
            append_registry(cfg["run"].get("registry", "runs/registry.csv"), {
                **meta, "steps": tr.get("steps", trainer.step), "eval_mean": final.get("eval_mean", float("nan")),
                "eval_p95": final.get("eval_p95", float("nan")), "eval_pass": final.get("eval_pass", float("nan")),
                "base_mean": base.get("base_mean", float("nan")), "base_p95": base.get("base_p95", float("nan")),
                "base_pass": base.get("base_pass", float("nan")), "best_eval_mean": trainer.best_eval_mean,
                "wall_s": wall, "sps": tr.get("steps", 0) / max(tr.get("wall_time", 1e-9), 1e-9),
                "status": status, "timestamp": _now(), "run_dir": str(run_dir),
            })
        log(f"[done] status={status}  wall {wall:.0f} s  -> {run_dir}")
    return 0 if status != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
