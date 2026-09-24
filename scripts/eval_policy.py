"""Evaluate a simple policy on ChaseEnv with the app's own metric (per-path Error %).

    uv run python scripts/eval_policy.py --policy oracle --profile ideal --speed 100 --size 10 --paths 32
    uv run python scripts/eval_policy.py --table            # echo + oracle on ideal/nominal x 3 cells

Prints mean / p95 Error % over completed paths and the pass rate (Error % < 1), from the twin's per-tick
ground truth (flagged ticks / ticks per path, exactly the app's Err_cnt / ticks at the path end).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chase.envs.chase_env import ChaseEnv
from chase.envs.policies import make_policy, oracle_base

CELLS = ((100, 10), (200, 50), (500, 10))


def evaluate(policy: str, profile: str, speed: int, size: float, paths: int, seed: int = 100_000,
             n_envs: int = 8, action_mode: str = "pure", max_steps: int = 200_000) -> dict:
    """Run until ``paths`` paths have completed (over ``n_envs`` envs); returns the metrics dict."""
    kw = {}
    if policy == "oracle":  # exact oracle: residual mode around the oracle base, a = 0
        action_mode, kw = "residual", {"base_fn": oracle_base}
    B = max(1, min(n_envs, paths))
    env = ChaseEnv(n_envs=B, profile=profile, speed=speed, size=size, action_mode=action_mode, **kw)
    pol = make_policy(policy, seed)
    obs, _ = env.reset(seed=seed)
    errs: list[float] = []
    n_steps = 0
    t0 = time.perf_counter()
    while len(errs) < paths and n_steps < max_steps:
        a = pol.act(obs, env)
        obs, _r, _term, _trunc, info = env.step(a)
        errs.extend(e for _b, _pid, e, _n in info["path_done"])
        n_steps += 1
    dt = time.perf_counter() - t0
    e = np.asarray(errs[:paths], np.float64)
    return {
        "policy": policy, "profile": profile, "speed": speed, "size": size, "n_paths": int(e.size),
        "mean": float(e.mean()) if e.size else float("nan"),
        "p95": float(np.percentile(e, 95)) if e.size else float("nan"),
        "pass_rate": float(np.mean(e < 1.0)) if e.size else float("nan"),
        "steps_per_s": B * n_steps / dt, "n_envs": B, "steps": n_steps,
    }


def fmt(r: dict) -> str:
    return (f"{r['policy']:6s} {r['profile']:8s} speed={r['speed']:3d} size={r['size']:5.1f}  "
            f"paths={r['n_paths']:4d}  mean={r['mean']:6.2f} %  p95={r['p95']:6.2f} %  "
            f"pass={100 * r['pass_rate']:5.1f} %  ({r['steps_per_s']:,.0f} steps/s, B={r['n_envs']})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=["echo", "hold", "oracle", "random"], default="echo")
    ap.add_argument("--profile", default="nominal")
    ap.add_argument("--speed", type=int, default=200)
    ap.add_argument("--size", type=float, default=50)
    ap.add_argument("--paths", type=int, default=32, help="completed paths to score (over all envs)")
    ap.add_argument("--seed", type=int, default=100_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--action-mode", choices=["pure", "residual", "gate"], default="pure")
    ap.add_argument("--table", action="store_true", help="echo + oracle on ideal/nominal x the 3 headline cells")
    args = ap.parse_args()
    if args.table:
        print("| profile | speed | size | echo mean | echo p95 | echo pass | oracle mean | oracle p95 | oracle pass |")
        print("|---|---|---|---|---|---|---|---|---|")
        for profile in ("ideal", "nominal"):
            for speed, size in CELLS:
                e = evaluate("echo", profile, speed, size, args.paths, args.seed, args.n_envs)
                o = evaluate("oracle", profile, speed, size, args.paths, args.seed, args.n_envs)
                print(f"| {profile} | {speed} | {size} | {e['mean']:.2f} | {e['p95']:.2f} | {100 * e['pass_rate']:.0f} % "
                      f"| {o['mean']:.2f} | {o['p95']:.2f} | {100 * o['pass_rate']:.0f} % |")
        return
    print(fmt(evaluate(args.policy, args.profile, args.speed, args.size, args.paths, args.seed, args.n_envs,
                       args.action_mode)))


if __name__ == "__main__":
    main()
