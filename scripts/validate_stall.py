"""Validate ``chase.classical.stall.StallDetector`` against the twin's ground-truth UI stalls.

The twin (``chase/sim/core.py``) adds a stall to one UI tick's delay; a thin subclass records every stall
(freeze start = the tick's scheduled time without the stall, length) and every drawn tick.  The green's motion does
not depend on the blue, so the packet stream alone is replayed into the detector (no controller).

Metrics per (profile, speed): event recall / precision (a detected final event matches a true stall whose freeze
starts within ``--match-ms`` of its onset estimate; several true stalls may share one event), length error of the
matched events, recall split by the green's true speed at the stall (slow < 0.3 px/ms: pixel-invisible), the
per-path total (sum of stalls between two junctions: true vs estimated), and the ``active`` flag.

    uv run python scripts/validate_stall.py --profiles s_relaxed s_heavy --speeds 200 300 100 --seeds 4 --dur 60
    uv run python scripts/validate_stall.py ... --knobs '{"thr_ms": 10, "z_thr": 3}'

Seeds are dev seeds (< 100000; default 1000 + k).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from chase.classical.stall import StallDetector
from chase.sim.core import VecTwin, load_spec
from chase.sim.timing import load_profiles


class GTTwin(VecTwin):
    """B = 1 twin that logs its stalls (freeze start ms, length ms) and its drawn ticks (t ms, path id, x, y)."""

    def _alloc(self) -> None:
        super()._alloc()
        self.gt_stalls: list[tuple[float, float]] = []
        self.gt_ticks: list[tuple[float, int, int, int]] = []

    def _schedule_ui(self, e, periods) -> None:
        t0 = self.t_ui[e].copy()
        n0 = self.n_stalls[e].copy()
        super()._schedule_ui(e, periods)
        per = np.broadcast_to(np.asarray(periods, float), e.shape)
        for i, b in enumerate(e):
            if self.n_stalls[b] > n0[i]:
                exp_us = float(per[i]) * float(self.tp["ui_tick"][b]) * 1000.0
                L = (float(self.t_ui[b] - t0[i]) - exp_us) / 1000.0  # includes this tick's jitter (σ ≤ 0.5 ms)
                self.gt_stalls.append(((float(t0[i]) + exp_us) / 1000.0, L))

    def _ui_tick(self, e) -> None:
        t = self.t_ui[e].copy()
        tk0 = self.ticks[e].copy()
        pid0 = self.path_id[e].copy()
        super()._ui_tick(e)
        for i, b in enumerate(e):
            if self.ticks[b] > tk0[i] and self.path_id[b] == pid0[i]:
                self.gt_ticks.append((float(t[i]) / 1000.0, int(self.path_id[b]), int(self.green_pos[b, 0]),
                                      int(self.green_pos[b, 1])))


def run_stream(profile: str, speed: int, size: float, seed: int, dur_s: float, knobs: dict) -> dict:
    spec = load_spec(REPO / "configs" / "spec.yaml")
    prof = load_profiles(REPO / "configs" / "sim_profiles.yaml")[profile]
    tw = GTTwin(1, spec, prof, seed, speed=speed, size=size)
    det = StallDetector(float(spec["timing_ms"]["tx_snapshot_refresh"]["value"]),
                        float(spec["timing_ms"]["ui_tick"]["value"]), **knobs)
    active_log = []  # (t, active)
    while True:
        p = tw.next_packet()
        t = float(p.t_us[0]) / 1000.0
        det.observe(t, int(p.gx[0]), int(p.gy[0]))
        active_log.append((t, det.active, det.clock.t_change_real))
        if t > dur_s * 1000.0:
            break
    return {"det": det, "stalls": tw.gt_stalls, "ticks": np.array(tw.gt_ticks), "active": active_log,
            "tick_ms": float(tw.tp["ui_tick"][0])}


def evaluate(runs: list[dict], match_ms: float) -> dict:
    tp = fn = fp = fp_junc = 0
    errs, rec_fast, rec_slow = [], [], []
    path_rows = []
    act_tp = act_long = act_fp_ep = 0
    for r in runs:
        det: StallDetector = r["det"]
        ev = list(det.events)
        tk = r["ticks"]
        tt = tk[:, 0]
        t_lo = r["active"][0][0] + 400.0   # detector warm-up (samples before the first window)
        t_hi = r["active"][-1][0] - 300.0  # the final decision needs na samples after the step
        gts = [(s, L) for s, L in r["stalls"] if t_lo < s < t_hi]
        ev_in = [e for e in ev if t_lo - match_ms < e.onset_ms < t_hi + match_ms]
        used = set()
        for s, L in gts:
            m = [k for k, e in enumerate(ev_in) if abs(e.onset_ms - s) <= match_ms]
            # true speed of the green around the stall (px/ms over the preceding 8 ticks)
            i = int(np.searchsorted(tt, s))
            a = max(i - 8, 0)
            spd = float(np.hypot(*(tk[i - 1, 2:4] - tk[a, 2:4])) / max(tt[i - 1] - tt[a], 1e-3)) if i > a + 1 else 0.0
            hit = bool(m)
            (rec_fast if spd >= 0.3 else rec_slow).append(hit)
            if hit:
                tp += 1
                k = min(m, key=lambda k: abs(ev_in[k].onset_ms - s))
                used.add(k)
                errs.append(ev_in[k].length_ms - L)
            else:
                fn += 1
        pid = tk[:, 1]
        starts = tt[np.flatnonzero(np.diff(pid) != 0) + 1]  # first tick of each path
        fps = [k for k in range(len(ev_in)) if k not in used and
               not any(abs(ev_in[k].onset_ms - s) <= match_ms for s, _ in r["stalls"])]
        fp += len(fps)
        fp_junc += sum(1 for k in fps if np.any(np.abs(starts - ev_in[k].onset_ms) < 80.0))
        # per-path totals between junctions
        for a, b in itertools.pairwise(starts):
            if a < t_lo or b > t_hi:
                continue
            tr = sum(L for s, L in r["stalls"] if a <= s < b)
            es = sum(e.length_ms for e in ev if a <= e.onset_ms < b)
            path_rows.append((tr, es))
        # active flag: long stalls (> 1.5 refresh) seen as active; active episodes with no stall nearby
        al = r["active"]
        eps = []
        for i in range(1, len(al)):
            if al[i][1] and not al[i - 1][1]:
                eps.append(al[i][0])
        for s, L in gts:
            if L > 60.0:
                act_long += 1
                act_tp += any(s < t0 < s + L + 160.0 for t0 in eps)
        act_fp_ep += sum(1 for t0 in eps if t_lo < t0 < t_hi
                         and not any(s - 20.0 < t0 < s + L + 200.0 for s, L in r["stalls"]))
    pr = np.array(path_rows) if path_rows else np.zeros((0, 2))
    e = np.array(errs) if errs else np.zeros(0)
    return {
        "n_true": tp + fn, "tp": tp, "fn": fn, "fp": fp, "fp_near_junction": fp_junc,
        "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
        "recall_fast": float(np.mean(rec_fast)) if rec_fast else float("nan"),
        "recall_slow": float(np.mean(rec_slow)) if rec_slow else float("nan"),
        "n_fast": len(rec_fast), "n_slow": len(rec_slow),
        "len_err_mean": float(e.mean()) if e.size else float("nan"),
        "len_err_sd": float(e.std()) if e.size else float("nan"),
        "len_err_mae": float(np.abs(e).mean()) if e.size else float("nan"),
        "n_paths": int(pr.shape[0]),
        "path_true_mean": float(pr[:, 0].mean()) if pr.size else float("nan"),
        "path_true_sd": float(pr[:, 0].std()) if pr.size else float("nan"),
        "path_resid_sd": float(np.std(pr[:, 0] - pr[:, 1])) if pr.size else float("nan"),
        "path_resid_bias": float(np.mean(pr[:, 1] - pr[:, 0])) if pr.size else float("nan"),
        "active_long_recall": act_tp / max(act_long, 1), "n_long": act_long, "active_fp_episodes": act_fp_ep,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", nargs="+", default=["s_relaxed"])
    ap.add_argument("--speeds", nargs="+", type=int, default=[200])
    ap.add_argument("--size", type=float, default=50.0)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--dur", type=float, default=60.0, help="seconds of twin time per seed")
    ap.add_argument("--match-ms", type=float, default=45.0)
    ap.add_argument("--knobs", default="{}", help="JSON StallDetector knobs")
    ap.add_argument("--json", default=None, help="write the metrics here")
    args = ap.parse_args(argv)
    if args.seed0 + args.seeds > 100_000:
        raise SystemExit("validation uses dev seeds (< 100000)")
    knobs = json.loads(args.knobs)
    out = {}
    for prof in args.profiles:
        for sp in args.speeds:
            runs = [run_stream(prof, sp, args.size, args.seed0 + k, args.dur, knobs) for k in range(args.seeds)]
            m = evaluate(runs, args.match_ms)
            out[f"{prof}/{sp}"] = m
            print(f"{prof:10s} N={sp:3d}: stalls {m['n_true']:4d} recall {m['recall']:.2f} (fast {m['recall_fast']:.2f} "
                  f"n={m['n_fast']}, slow {m['recall_slow']:.2f} n={m['n_slow']}) precision {m['precision']:.2f} "
                  f"(fp {m['fp']}, {m['fp_near_junction']} at junctions) | len err {m['len_err_mean']:+.1f}±{m['len_err_sd']:.1f} ms | per-path total "
                  f"{m['path_true_mean']:.0f}±{m['path_true_sd']:.0f} ms, residual sd {m['path_resid_sd']:.1f} "
                  f"bias {m['path_resid_bias']:+.1f} (n={m['n_paths']}) | active: long-stall recall "
                  f"{m['active_long_recall']:.2f} (n={m['n_long']}), false episodes {m['active_fp_episodes']}",
                  flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps({"knobs": knobs, "args": vars(args), "metrics": out}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
