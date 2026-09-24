"""Sanity check 1: SAC on Pendulum-v1 with B parallel envs must reach mean eval return >= threshold.

Usage: uv run python scripts/sanity_pendulum.py [--config configs/sac_pendulum.yaml] [--steps N] [--seed S]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import gymnasium as gym
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chase.rl.sac import SACConfig
from chase.rl.trainer import GymVecEnv, TrainConfig, Trainer
from chase.rl.utils import benchmark_actor_latency, load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sac_pendulum.yaml")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threshold", type=float, default=-200.0)
    ap.add_argument("--env-id", default="Pendulum-v1")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tc = TrainConfig.from_dict(cfg["train"])
    if args.steps is not None:
        tc.total_steps = args.steps
    if args.seed is not None:
        tc.seed = args.seed
    if args.device is not None:
        tc.device = args.device
    sc = SACConfig.from_dict(cfg["sac"])

    env = GymVecEnv(lambda: gym.make(args.env_id), tc.n_envs)
    eval_env = GymVecEnv(lambda: gym.make(args.env_id), tc.eval_episodes)

    def progress(row: dict) -> None:
        if "eval_return" in row:
            print(f"[eval ] step {row['step']:6d}  t={row['time']:6.1f}s  return {row['eval_return']:8.1f}", flush=True)
        else:
            print(
                f"[train] step {row['step']:6d}  t={row['time']:6.1f}s  ret {row['train_return']:8.1f}  "
                f"q {row.get('q1_mean', float('nan')):7.2f}  alpha {row.get('alpha', float('nan')):.3f}",
                flush=True,
            )

    trainer = Trainer(env, eval_env, sc, tc, progress_fn=progress)
    print(f"device={trainer.device}  n_envs={tc.n_envs}  utd={tc.utd}  batch={tc.batch_size}  seed={tc.seed}")
    t0 = time.time()
    summary = trainer.train()
    wall = time.time() - t0

    hist = summary["eval_history"]
    best = max(hist, key=lambda r: r["eval_return"])
    first_pass = next((r for r in hist if r["eval_return"] >= args.threshold), None)
    print("\nEval curve:")
    for r in hist:
        print(f"  step {r['step']:6d}  return {r['eval_return']:8.1f}")
    print(f"best {best['eval_return']:.1f} at step {best['step']}; wall {wall:.0f}s "
          f"({summary['steps'] / wall:.0f} env-steps/s incl. updates)")

    out = Path(tc.log_dir) / "actor_scripted.pt"
    trainer.agent.export_torchscript(out, trainer.norm)
    lat = benchmark_actor_latency(torch.jit.load(str(out)), env.obs_dim)
    print(f"scripted actor latency (1 obs, CPU, 1 thread): mean {lat['mean_ms']:.3f} ms  "
          f"p50 {lat['p50_ms']:.3f}  p95 {lat['p95_ms']:.3f}")

    if first_pass is None:
        print(f"FAIL: never reached {args.threshold} within {summary['steps']} steps")
        return 1
    print(f"PASS: reached {args.threshold} at step {first_pass['step']} (return {first_pass['eval_return']:.1f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
