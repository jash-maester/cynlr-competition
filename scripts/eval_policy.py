"""Evaluate a simple policy or a classical controller on ChaseEnv with the app's own metric (per-path Error %).

    uv run python scripts/eval_policy.py --policy oracle --profile ideal --speed 100 --size 10 --paths 32
    uv run python scripts/eval_policy.py --table                      # echo + oracle on ideal/nominal x 3 cells
    uv run python scripts/eval_policy.py --table --command-clock      # same, one step per 5.5 ms client clock slot
    uv run python scripts/eval_policy.py --controller echo --command-clock 5.5 --profile nominal --speed 500 --size 10

Prints mean / p95 Error % over completed paths and the pass rate (Error % < 1), from the twin's per-tick
ground truth (flagged ticks / ticks per path, exactly the app's Err_cnt / ticks at the path end), plus the
mean of the controller's numeric ``diagnostics()`` at the end of the run.  ``--command-clock`` without a
value uses the safe default (5.5 ms = one command per nominal UI tick; the RX apply floor is 5 ms).
``--controller NAME`` looks the name up in ``chase.classical.registry`` when it exists, else only ``echo``.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chase.classical.base import EchoController
from chase.envs.chase_env import ChaseEnv
from chase.envs.policies import make_policy, oracle_base

CELLS = ((100, 10), (200, 50), (500, 10))
SAFE_COMMAND_CLOCK_MS = 5.5


def make_controller(name: str):
    """One fresh controller by name: ``chase.classical.registry.make`` if available, else ``echo`` only."""
    try:
        from chase.classical.registry import make  # type: ignore[import-not-found]
    except ImportError:
        if name == "echo":
            return EchoController()
        raise SystemExit(f"controller {name!r}: chase.classical.registry not available; only 'echo' is built in")
    return make(name)


def evaluate(policy: str, profile: str, speed: int, size: float, paths: int, seed: int = 100_000,
             n_envs: int = 8, action_mode: str = "pure", max_steps: int = 200_000,
             command_clock: float | None = None, controller: str | None = None) -> dict:
    """Run until ``paths`` paths have completed (over ``n_envs`` envs); returns the metrics dict."""
    kw = {}
    if controller is not None:
        action_mode, policy = "controller", f"ctl:{controller}"
        kw = {"controllers": lambda: make_controller(controller)}
    elif policy == "oracle":  # exact oracle: residual mode around the oracle base, a = 0
        action_mode, kw = "residual", {"base_fn": oracle_base}
    B = max(1, min(n_envs, paths))
    env = ChaseEnv(n_envs=B, profile=profile, speed=speed, size=size, action_mode=action_mode,
                   command_clock_ms=command_clock, **kw)
    pol = make_policy("echo" if controller is not None else policy, seed)
    obs, _ = env.reset(seed=seed)
    errs: list[float] = []
    n_steps = 0
    pending = 0.0
    t0 = time.perf_counter()
    while len(errs) < paths and n_steps < max_steps:
        a = pol.act(obs, env)
        obs, _r, _term, _trunc, info = env.step(a)
        errs.extend(e for _b, _pid, e, _n in info["path_done"])
        pending += float(info["pending_cmds"].mean())
        n_steps += 1
    dt = time.perf_counter() - t0
    e = np.asarray(errs[:paths], np.float64)
    return {
        "policy": policy, "profile": profile, "speed": speed, "size": size, "n_paths": int(e.size),
        "mean": float(e.mean()) if e.size else float("nan"),
        "p95": float(np.percentile(e, 95)) if e.size else float("nan"),
        "pass_rate": float(np.mean(e < 1.0)) if e.size else float("nan"),
        "steps_per_s": B * n_steps / dt, "n_envs": B, "steps": n_steps,
        "command_clock": command_clock, "pending_mean": pending / max(n_steps, 1),
        "diag": env.bank.mean_diagnostics() if env.bank is not None else {},
    }


def fmt(r: dict) -> str:
    clock = "packet" if r["command_clock"] is None else f"clock={r['command_clock']:.1f}ms"
    s = (f"{r['policy']:10s} {r['profile']:8s} speed={r['speed']:3d} size={r['size']:5.1f} {clock:12s} "
         f"paths={r['n_paths']:4d}  mean={r['mean']:6.2f} %  p95={r['p95']:6.2f} %  "
         f"pass={100 * r['pass_rate']:5.1f} %  pending={r['pending_mean']:.2f}  "
         f"({r['steps_per_s']:,.0f} steps/s, B={r['n_envs']})")
    if r["diag"]:
        s += "\n    diagnostics (mean over envs): " + ", ".join(f"{k}={v:.4g}" for k, v in r["diag"].items())
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", choices=["echo", "hold", "oracle", "random"], default="echo")
    ap.add_argument("--controller", default=None, help="classical controller name (action_mode=controller)")
    ap.add_argument("--profile", default="nominal")
    ap.add_argument("--speed", type=int, default=200)
    ap.add_argument("--size", type=float, default=50)
    ap.add_argument("--paths", type=int, default=32, help="completed paths to score (over all envs)")
    ap.add_argument("--seed", type=int, default=100_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--action-mode", choices=["pure", "residual", "gate"], default="pure")
    ap.add_argument("--command-clock", type=float, nargs="?", const=SAFE_COMMAND_CLOCK_MS, default=None,
                    metavar="MS", help=f"one step per client clock slot of MS ms (default {SAFE_COMMAND_CLOCK_MS})")
    ap.add_argument("--table", action="store_true",
                    help="echo + oracle (+ --controller) on ideal/nominal x the 3 headline cells")
    args = ap.parse_args()
    if args.table:
        cols = ["echo", "oracle"] + ([f"ctl:{args.controller}"] if args.controller else [])
        clock = "packet-driven" if args.command_clock is None else f"command clock {args.command_clock} ms"
        print(f"steps: {clock}; seed {args.seed}; {args.paths} paths over {args.n_envs} envs")
        print("| profile | speed | size | " + " | ".join(f"{c} mean | {c} p95 | {c} pass" for c in cols) + " |")
        print("|---|---|---|" + "---|" * (3 * len(cols)))
        for profile in ("ideal", "nominal"):
            for speed, size in CELLS:
                cells = []
                runs = [evaluate("echo", profile, speed, size, args.paths, args.seed, args.n_envs,
                                 command_clock=args.command_clock),
                        evaluate("oracle", profile, speed, size, args.paths, args.seed, args.n_envs,
                                 command_clock=args.command_clock)]
                if args.controller:
                    runs.append(evaluate("echo", profile, speed, size, args.paths, args.seed, args.n_envs,
                                         command_clock=args.command_clock, controller=args.controller))
                for r in runs:
                    cells.append(f"{r['mean']:.2f} | {r['p95']:.2f} | {100 * r['pass_rate']:.0f} %")
                print(f"| {profile} | {speed} | {size} | " + " | ".join(cells) + " |")
        return
    print(fmt(evaluate(args.policy, args.profile, args.speed, args.size, args.paths, args.seed, args.n_envs,
                       args.action_mode, command_clock=args.command_clock, controller=args.controller)))


if __name__ == "__main__":
    main()
