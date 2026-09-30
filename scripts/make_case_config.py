"""Case-study config: one app setting, lead variants interleaved in short deterministic-eval blocks (A/B/C... in a
fresh random order each round), plus an echo block per round. Every variant sees the same app launch, agent and a
similar path mix, so differences between variants are not confounded with run-to-run path variation.

    uv run python scripts/make_case_config.py --speed 100 --size 10 --rounds 5 --out configs/cs_100_10.yaml

Variants (lead overrides, see chase/online/perturb.py `lead` blocks):
    base      two-point lead, tau 45 ms              (the configuration of all sweeps)
    tp70      two-point lead, tau 70 ms
    q45       quadratic lead, tau 45 ms
    q70       quadratic lead, tau 70 ms
    tp45c     two-point lead, tau 45 ms, intra-snapshot extrapolation
    q70c      quadratic lead, tau 70 ms, intra-snapshot extrapolation
    tp45cg    two-point 45 ms, extrapolation at a gentler 24 ms resend, to limit the app backlog (the resend interval
              must stay under the app's 30 ms idle reset, so 24 ms is the gentlest usable rate at an 8 ms tick)
    q70cg     quadratic 70 ms, extrapolation at 24 ms resend
    q90       quadratic lead, tau 90 ms
    q90cg     quadratic 90 ms, extrapolation at 24 ms resend (speed-500 push, 29 Sep)
    q110cg    quadratic 110 ms, extrapolation at 24 ms resend
    q90c      quadratic 90 ms, extrapolation at 16 ms resend
    tp90cg    two-point 90 ms, extrapolation at 24 ms resend
    L85c      learned predictor (chase/online/learned_lead.py), 85 ms ahead, re-queried on every 24 ms resend
    L100c     learned, 100 ms ahead, re-queried on resends
    L85       learned, 85 ms ahead, fixed between snapshots
    echo      plain copying (reference)
"""
from __future__ import annotations

import argparse
import random

import yaml

VARIANTS = {
    "base": {"method": "twopoint", "tau_ms": 45.0, "continuous": False},
    "tp70": {"method": "twopoint", "tau_ms": 70.0, "continuous": False},
    "q45": {"method": "poly2", "tau_ms": 45.0, "continuous": False},
    "q70": {"method": "poly2", "tau_ms": 70.0, "continuous": False},
    "tp45c": {"method": "twopoint", "tau_ms": 45.0, "continuous": True},
    "q70c": {"method": "poly2", "tau_ms": 70.0, "continuous": True},
    "tp45cg": {"method": "twopoint", "tau_ms": 45.0, "continuous": True, "resend_every": 3},  # gentle: 24 ms
    "q70cg": {"method": "poly2", "tau_ms": 70.0, "continuous": True, "resend_every": 3},
    "q90": {"method": "poly2", "tau_ms": 90.0, "continuous": False},
    "q90cg": {"method": "poly2", "tau_ms": 90.0, "continuous": True, "resend_every": 3},
    "q110cg": {"method": "poly2", "tau_ms": 110.0, "continuous": True, "resend_every": 3},
    "q90c": {"method": "poly2", "tau_ms": 90.0, "continuous": True},
    "tp90cg": {"method": "twopoint", "tau_ms": 90.0, "continuous": True, "resend_every": 3},
    "L85c": {"method": "learned", "h_ms": 85.0, "tau_ms": 70.0, "continuous": True, "resend_every": 3},
    "L100c": {"method": "learned", "h_ms": 100.0, "tau_ms": 70.0, "continuous": True, "resend_every": 3},
    "L85": {"method": "learned", "h_ms": 85.0, "tau_ms": 70.0, "continuous": False},
    "echo": None,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=int, required=True)
    ap.add_argument("--size", type=float, required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--block-s", type=float, default=60.0)
    ap.add_argument("--warmup-s", type=float, default=180.0)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--learned-weights", default="models/learned_lead_500.npz")
    ap.add_argument("--init-from", default="runs/online/sweep_full/ckpt/latest.pt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    names = a.variants.split(",")
    rng = random.Random(a.seed)
    sched, blocks = [], []
    t = a.warmup_s
    for r in range(a.rounds):
        order = names[:]
        rng.shuffle(order)
        for v in order:
            if VARIANTS[v] is None:
                sched.append({"kind": "mode", "at_s": t, "dur_s": a.block_s, "mode": "echo"})
            else:
                sched.append({"kind": "mode", "at_s": t, "dur_s": a.block_s, "mode": "eval"})
                sched.append({"kind": "lead", "at_s": t, "dur_s": a.block_s, **VARIANTS[v]})
            blocks.append({"round": r, "variant": v, "t0": t, "t1": t + a.block_s})
            t += a.block_s
    cfg = {
        "app": {"speed": a.speed, "size": a.size, "send_config": True, "speed_click_task": "CynLR-ClickSpeed"},
        "probe": {"on_connect": False}, "trust": {"hi_init": [1200, 790], "grow_px": 0},
        "schedule": {"echo_at_start": False, "echo_every_min": 0, "eval_every_min": 0},
        "learner": {"init_from": a.init_from},
        "lead": {"enabled": True, "method": "twopoint", "tau_ms": 45.0,
                 **({"learned": {"weights": a.learned_weights, "h_ms": 85.0, "online": True}}
                    if any(VARIANTS[v] and VARIANTS[v]["method"] == "learned" for v in names) else {})},
        "explore": {"enabled": True, "t_decay_s": 10.0},
        "action": {"tol_scale": 1.0},
        "perturb": {"seed": a.seed, "schedule": sched},
        "case": {"speed": a.speed, "size": a.size, "block_s": a.block_s, "warmup_s": a.warmup_s,
                 "variants": {k: VARIANTS[k] for k in names}, "blocks": blocks},
    }
    hours = t / 3600.0
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(f"# Case study {a.speed}/{a.size:.0f}: {len(names)} variants x {a.rounds} rounds x {a.block_s:.0f} s "
                f"after {a.warmup_s:.0f} s warm-up = {hours:.2f} h. scripts/make_case_config.py\n")
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=None, width=120)
    print(f"{a.out}: {len(blocks)} blocks, {hours:.2f} h")


if __name__ == "__main__":
    main()
