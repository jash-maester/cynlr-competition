"""Sanity check 2: SAC on the 1-D toy-lead env must learn to lead the target by +v*d.

Usage: uv run python scripts/sanity_toylead.py [--config configs/sac_toylead.yaml] [--steps N] [--seed S]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chase.envs.toy_lead import ToyLeadConfig, ToyLeadEnv
from chase.rl.sac import SACConfig
from chase.rl.trainer import TrainConfig, Trainer
from chase.rl.utils import benchmark_actor_latency, load_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sac_toylead.yaml")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threshold", type=float, default=0.05)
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
    ec = ToyLeadConfig.from_dict(cfg.get("env", {}))

    env = ToyLeadEnv(tc.n_envs, ec, seed=tc.seed)
    eval_env = ToyLeadEnv(tc.eval_episodes, ec, seed=tc.eval_seed)

    # reference: echo policy (a = p_t) has mean error ~ v_max/2; the optimal lead has ~0
    echo_err = _policy_error(eval_env, lambda o: o[:, :1], tc)
    lead_err = _policy_error(eval_env, lambda o: o[:, :1] + ec.delay * o[:, 1:2], tc)
    print(f"reference mean|err|: echo {echo_err:.4f}   optimal lead {lead_err:.4f}   threshold {args.threshold}")

    def progress(row: dict) -> None:
        if "eval_return" in row:
            print(f"[eval ] step {row['step']:6d}  t={row['time']:5.1f}s  return {row['eval_return']:7.3f}  "
                  f"mean|err| {row['eval_abs_error']:.4f}", flush=True)

    trainer = Trainer(env, eval_env, sc, tc, progress_fn=progress)
    print(f"device={trainer.device}  n_envs={tc.n_envs}  v_max={ec.v_max}  delay={ec.delay}  horizon={ec.horizon}")
    t0 = time.time()
    summary = trainer.train()
    wall = time.time() - t0
    final = trainer.evaluate(n_episodes=64, seed=tc.eval_seed + 1)
    err = final["eval_abs_error"]
    print(f"\nfinal eval over 64 episodes: mean|err| {err:.4f}  "
          f"({summary['steps']} steps, wall {wall:.0f}s)")

    # probe the learned lead directly: obs = (p, v_hat, prev_a) with p = 0
    print("learned lead vs v (obs p=0):")
    for v in np.linspace(-ec.v_max, ec.v_max, 5):
        obs = np.array([[0.0, v, 0.0]], np.float32)
        a = float(trainer.agent.act(trainer.norm.normalize(obs), deterministic=True)[0, 0])
        print(f"  v={v:+.3f}  action={a:+.4f}  optimal={ec.delay * v:+.4f}")

    out = Path(tc.log_dir) / "actor_scripted.pt"
    trainer.agent.export_torchscript(out, trainer.norm)
    lat = benchmark_actor_latency(torch.jit.load(str(out)), env.obs_dim)
    print(f"scripted actor latency (1 obs, CPU, 1 thread): mean {lat['mean_ms']:.3f} ms  p95 {lat['p95_ms']:.3f}")

    if err >= args.threshold:
        print(f"FAIL: mean|err| {err:.4f} >= {args.threshold}")
        return 1
    print(f"PASS: mean|err| {err:.4f} < {args.threshold}")
    return 0


def _policy_error(env: ToyLeadEnv, policy, tc: TrainConfig, n_episodes: int = 64) -> float:
    obs, _ = env.reset(seed=tc.eval_seed)
    errs = []
    done_eps = 0
    while done_eps < n_episodes:
        obs, _, term, trunc, info = env.step(np.clip(policy(obs), -1, 1))
        errs.append(info["abs_error"])
        done_eps += int((term | trunc).sum())
    return float(np.mean(np.concatenate(errs)))


if __name__ == "__main__":
    raise SystemExit(main())
