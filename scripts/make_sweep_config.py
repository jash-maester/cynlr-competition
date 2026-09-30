"""Generate a speed x size sweep config (plans/12): one continuous run that walks the grid in a seeded random order,
with anchor cells repeated for drift, each cell = settle / train / eval / echo phases on the schedule clock.

    uv run python scripts/make_sweep_config.py --grid coarse --out configs/sweep_coarse.yaml
    uv run python scripts/make_sweep_config.py --grid full --out configs/sweep_full.yaml
    uv run python scripts/make_sweep_config.py --grid coarse --blind --out configs/sweep_coarse_blind.yaml

Each cell starts with a 'C' frame (speed, size; the actor triggers the speed-click operator task so the pace follows)
that is `inform: true` (the agent is told the setting) unless --blind. The cell list with its phase times is also
written under `sweep:` in the config, for the report.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GRIDS = {
    "coarse": ([100, 200, 300, 400, 500], [10, 30, 50, 70, 100]),
    "full": (list(range(100, 501, 50)), list(range(10, 101, 10))),
}


# Speed-scheduled lead, from the case studies (28-29 Sep): at speeds 100-150 two-point 45 ms with intra-snapshot
# extrapolation at a 24 ms resend (100/20: 0.97 -> 0.47 %, 100/10: 0.64 -> 0.40 %); 200-450 the sweep default
# (informed sweeps already <= 1 %); 500 quadratic 70 ms + extrapolation at 24 ms (500/30: 49.7 -> 19.8 %).
# Blind runs key it on the green's measured pace (blind sweep 3 medians: speed 100 ~200 px/s, 200 ~100, 300 ~70,
# 400 ~57, 500 ~51).
LEAD_SCHEDULE_SPEED = [
    {"max_speed": 150, "method": "twopoint", "tau_ms": 45.0, "continuous": True, "resend_every": 3},
    {"max_speed": 450, "method": "twopoint", "tau_ms": 45.0, "continuous": False},
    {"max_speed": 10000, "method": "poly2", "tau_ms": 70.0, "continuous": True, "resend_every": 3},
]
# Blind v3 (29 Sep evening): the tight-tolerance band is picked by the flag fit's tolerance, not the pace.
LEAD_SCHEDULE_PACE_TOL = [
    {"min_pace_px_s": 150, **LEAD_SCHEDULE_SPEED[0]},
    {"tight": True, **LEAD_SCHEDULE_SPEED[2]},
    {**LEAD_SCHEDULE_SPEED[1]},
]
LEAD_SCHEDULE_PACE = [
    {"min_pace_px_s": 150, **LEAD_SCHEDULE_SPEED[0]},
    {"min_pace_px_s": 53, **LEAD_SCHEDULE_SPEED[1]},
    {"min_pace_px_s": 0, **LEAD_SCHEDULE_SPEED[2]},
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", choices=sorted(GRIDS), default="coarse")
    ap.add_argument("--cells", default=None, help="explicit cells 'speed:size,...' in this order (no shuffle, no anchors)")
    ap.add_argument("--settle-mode", choices=("train", "eval"), default="train")
    ap.add_argument("--freeze", action="store_true", help="retention test: learner makes no updates (utd 0)")
    ap.add_argument("--tol-scale", type=float, default=0.0, help="action.tol_scale (residual range = min(40, k x 2T))")
    ap.add_argument("--fast", action="store_true", help="fast constant-offset layer on (adapt.enabled; no state context)")
    ap.add_argument("--fast-v2", action="store_true", help="with --fast: wide search + lock-on (carry-over fix)")
    ap.add_argument("--lead-method", default="twopoint", choices=("twopoint", "poly2"))
    ap.add_argument("--lead-tau-ms", type=float, default=45.0)
    ap.add_argument("--lost-rate", type=float, default=0.0, help="explore.lost_rate: tolerance estimate relaxes below it")
    ap.add_argument("--lead-schedule", action="store_true",
                    help="speed-scheduled lead (case studies 28 Sep): keyed on the app speed, or on the measured pace if --blind")
    ap.add_argument("--lead-by-tol", action="store_true", help="blind: pick the speed-500 lead by the fitted tolerance")
    ap.add_argument("--tight-strict", action="store_true",
                    help="tight regime needs 3 consecutive fits, pace < 62 px/s, offset layer not lost (blind 6 fix)")
    ap.add_argument("--backlog-guard", type=float, default=0.0, help="lead.backlog_min_pk_s (0 = off)")
    ap.add_argument("--learned-lead", type=float, default=0.0,
                    help="> 0: the speed-500 / tight schedule entry uses the learned predictor this many ms ahead")
    ap.add_argument("--learned-weights", default="models/learned_lead_500.npz")
    ap.add_argument("--tol-calib", type=float, default=1.0, help="flag fit tol_calib_factor for estimates < 10 px")
    ap.add_argument("--feed-state", action="store_true", help="with --flagfit apply: estimates feed the policy state and reward")
    ap.add_argument("--flagfit", choices=("off", "log", "apply"), default="off",
                    help="online flag fit: log = estimates in the metrics only; apply = offset and tolerance used (the lag estimate is too noisy to steer the lead, Run A 29 Sep: 5-80 ms)")
    ap.add_argument("--settle-s", type=float, default=30.0)
    ap.add_argument("--train-s", type=float, default=90.0)
    ap.add_argument("--eval-s", type=float, default=60.0)
    ap.add_argument("--echo-s", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--init-from", default="runs/online/slow_500_s10/ckpt/latest.pt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cells:
        order = [(int(c.split(":")[0]), float(c.split(":")[1])) for c in a.cells.split(",")]
        anchors, half = [], -10
    else:
        speeds, sizes = GRIDS[a.grid]
        cells = [(sp, sz) for sp in speeds for sz in sizes]
        random.Random(a.seed).shuffle(cells)
        anchors = [(200, 50), (500, 50)]
        half = len(cells) // 2
        order = anchors + cells[:half] + [anchors[0]] + cells[half:] + [anchors[1], anchors[0]]
    cell_s = a.settle_s + a.train_s + a.eval_s + a.echo_s
    sched, table = [], []
    for i, (sp, sz) in enumerate(order):
        t0 = i * cell_s
        if i > 0:  # the first cell is set at connect (app.speed / app.size, send_config)
            sched.append({"kind": "config", "at_s": t0, "speed": int(sp), "size": float(sz), "inform": not a.blind})
        if a.settle_mode == "eval" and a.settle_s > 0:
            sched.append({"kind": "mode", "at_s": t0, "dur_s": a.settle_s, "mode": "eval"})
        te = t0 + a.settle_s + a.train_s
        sched.append({"kind": "mode", "at_s": te, "dur_s": a.eval_s, "mode": "eval"})
        sched.append({"kind": "mode", "at_s": te + a.eval_s, "dur_s": a.echo_s, "mode": "echo"})
        table.append({"i": i, "speed": int(sp), "size": float(sz), "t0": t0,
                      "anchor": (sp, sz) in anchors and i in (0, 1, half + 2, len(order) - 2, len(order) - 1)})
    sp0, sz0 = order[0]
    sched_speed, sched_tol = LEAD_SCHEDULE_SPEED, LEAD_SCHEDULE_PACE_TOL
    if a.learned_lead > 0:
        ll = {"method": "learned", "h_ms": a.learned_lead, "tau_ms": 70.0, "continuous": True, "resend_every": 3}
        sched_speed = [*LEAD_SCHEDULE_SPEED[:2], {**LEAD_SCHEDULE_SPEED[2], **ll}]
        sched_tol = [LEAD_SCHEDULE_PACE_TOL[0], {**LEAD_SCHEDULE_PACE_TOL[1], **ll}, LEAD_SCHEDULE_PACE_TOL[2]]
    cfg = {
        "app": {"speed": int(sp0), "size": float(sz0), "send_config": True, "speed_click_task": "CynLR-ClickSpeed"},
        "probe": {"on_connect": False}, "trust": {"hi_init": [1200, 790], "grow_px": 0},
        "schedule": {"echo_at_start": False, "echo_every_min": 0, "eval_every_min": 0},
        "learner": {"init_from": a.init_from, **({"utd": 0.0} if a.freeze else {})},
        "lead": {"enabled": True, "method": a.lead_method, "tau_ms": a.lead_tau_ms,
                 **({"schedule": (sched_tol if a.lead_by_tol else LEAD_SCHEDULE_PACE) if a.blind
                     else sched_speed,
                     "schedule_by": "pace" if a.blind else "setting"} if a.lead_schedule else {}),
                 **({"backlog_min_pk_s": a.backlog_guard} if a.backlog_guard > 0 else {}),
                 **({"learned": {"weights": a.learned_weights, "h_ms": a.learned_lead, "online": True}}
                    if a.learned_lead > 0 else {})},
        **({"flagfit": {"enabled": True, **({"apply_offset": True, "apply_tol": True, "feed_state": a.feed_state,
                                                "tol_calib_factor": a.tol_calib,
                                                **({"tight_n": 3, "tight_max_pace_px_s": 62.0,
                                                    "tight_exit_pace_px_s": 72.0} if a.tight_strict else {})}
                                            if a.flagfit == "apply" else {})}} if a.flagfit != "off" else {}),
        "explore": {"enabled": True, "t_decay_s": 10.0, **({"known_tol": False} if a.blind else {}),
                    **({"lost_rate": a.lost_rate} if a.lost_rate > 0 else {})},
        **({"adapt": {"enabled": True, **({"wide_search": True, "lock_on": True} if a.fast_v2 else {})}}
           if a.fast else {}),
        "action": {"tol_scale": a.tol_scale},
        "perturb": {"seed": a.seed, "schedule": sched},
        "sweep": {"grid": "cells" if a.cells else a.grid, "blind": a.blind, "lead_schedule": a.lead_schedule,
                  "flagfit": a.flagfit, "frozen": a.freeze, "phases_s": {"settle": a.settle_s, "train": a.train_s,
                                                                  "eval": a.eval_s, "echo": a.echo_s},
                  "cells": table},
    }
    hours = len(order) * cell_s / 3600.0
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(f"# Speed x size sweep ({a.grid}, {'blind' if a.blind else 'informed'}): {len(order)} cells x "
                f"{cell_s:.0f} s = {hours:.2f} h. Generated by scripts/make_sweep_config.py (plans/12).\n"
                f"# Run with: scripts/online_run.py --hours {hours + 0.02:.2f} --config {a.out}\n")
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=None, width=120)
    print(f"{a.out}: {len(order)} cells, {hours:.2f} h")


if __name__ == "__main__":
    main()
