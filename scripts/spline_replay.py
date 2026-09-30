"""Replay logged live packets through predictors and score each one on forecasting future snapshots.

    uv run python scripts/spline_replay.py rep_inf_s21 rep_inf_s23 --speed 500 --horizon-ms 80

Snapshots are exact samples of the app's path, so "what will the next snapshot show" is a clean, timing-free test
of a predictor. While the packets stream in, each predictor forecasts, at every packet time t, the content of a
snapshot first seen at t + H. When snapshot j really arrives at t_j, the forecasts whose targets bracket t_j are
interpolated and compared with it. H ~ 80 ms is what the live agent needs (the scored green is ~70 ms ahead of the
packet's snapshot, plus ~12 ms of command age).

Predictors:
* quad6     least-squares quadratic over the last 6 snapshots against their first-arrival times (the live agent's
            lead, `lead.method: poly2`);
* twopoint  velocity of the last two snapshots;
* spline    chase/classical/spline_ctrl.py SplineController: the app's path generator inverted exactly (linear in
            the seeds), on a tick clock; its forecasts come from the structural model when it is locked (struct_ok),
            else from its local polynomial.
Per cell (train + eval + echo phases of the sweep: whatever the agent did, the green's path is the same): error
percentiles per predictor, the share of |error| < 2T on both axes for the cell's tolerance, and how often the
structural model was locked.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chase.classical.base import ControllerConfig  # noqa: E402
from chase.classical.spline_ctrl import SplineController  # noqa: E402
from chase.online.reward import tolerance_T  # noqa: E402
from speed500_audit import load  # noqa: E402


def replay_cell(p, idx, speed: int, size: float, H: float, pane=(1300, 900)) -> dict:
    t = p["t_arrival_us"][idx].astype(float) / 1000.0
    g = np.stack([p["gx"][idx], p["gy"][idx]], 1).astype(float)
    ctrl = SplineController(hedge="hold")
    ctrl.reset(ControllerConfig(speed=int(speed), size=float(size), pane_w_guess=pane[0], pane_h_guess=pane[1]))
    snaps_t: list[float] = []
    snaps_g: list[np.ndarray] = []
    fc = {"quad6": [], "twopoint": [], "spline": []}   # (target time, forecast)
    locked = []
    truth = []                                           # (t_j, g_j)
    last = None
    for i in range(len(t)):
        us = int(p["t_arrival_us"][idx[i]])
        ctrl.observe(us, int(g[i, 0]), int(g[i, 1]), int(p["f8"][idx[i]]), int(p["f9"][idx[i]]),
                     bool(p["ex"][idx[i]]), bool(p["ey"][idx[i]]))
        if last is None or (g[i] != last).any():
            snaps_t.append(t[i])
            snaps_g.append(g[i].copy())
            truth.append((t[i], g[i].copy()))
            last = g[i].copy()
        if len(snaps_t) < 6:
            continue
        tt = np.array(snaps_t[-6:]) - t[i]
        gg = np.array(snaps_g[-6:])
        A = np.stack([np.ones_like(tt), tt, tt ** 2], 1)
        co = np.linalg.lstsq(A, gg, rcond=None)[0]
        fc["quad6"].append((t[i] + H, co[0] + co[1] * H + co[2] * H ** 2))
        v = (gg[-1] - gg[-2]) / max(tt[-1] - tt[-2], 1e-3)
        fc["twopoint"].append((t[i] + H, gg[-1] + v * (H - tt[-1])))
        if ctrl.phase.started and ctrl.fit.count > 0:
            x = t[i] + H - ctrl.snap.refresh_ms
            gt = ctrl.phase.predict(np.array([x]))
            g_end = ctrl.g_end
            if g_end is not None and np.floor(gt[0]) > g_end + 1:
                mu = np.full(2, np.nan)                 # beyond the path's end: the next path, not forecastable
            else:
                mu = ctrl._predict_ticks(gt)[0][0]
            fc["spline"].append((t[i] + H, np.asarray(mu, float)))
            locked.append(bool(ctrl.struct_ok))
    twoT = 2.0 * tolerance_T(speed, size)
    out = {"cell": f"{speed}/{int(size)}", "twoT": twoT, "n_snapshots": len(truth),
           "struct_locked_share": float(np.mean(locked)) if locked else 0.0}
    tj = np.array([x[0] for x in truth])
    gj = np.array([x[1] for x in truth])
    for name, lst in fc.items():
        if len(lst) < 10:
            continue
        ft = np.array([x[0] for x in lst])
        fg = np.array([x[1] for x in lst])
        ok = (tj > ft[0]) & (tj < ft[-1])
        pred = np.stack([np.interp(tj[ok], ft, fg[:, a]) for a in (0, 1)], 1)
        e = pred - gj[ok]
        good = np.isfinite(e).all(1)
        e = e[good]
        ae = np.abs(e)
        out[name] = {"n": int(len(e)), "p50": [float(v) for v in np.median(ae, 0)],
                     "p90": [float(v) for v in np.percentile(ae, 90, 0)],
                     "rms": float(np.sqrt((e ** 2).mean())),
                     "inside_2T": float((ae < twoT).all(1).mean()),
                     "inside_4px": float((ae < 4.0).all(1).mean()), "inside_2p4px": float((ae < 2.4).all(1).mean()),
                     "inside_0p8px": float((ae < 0.8).all(1).mean()), "coverage": float(good.mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--speed", type=int, default=500)
    ap.add_argument("--horizon-ms", type=float, default=80.0)
    ap.add_argument("--data", default="data/online")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    res = []
    for run in a.runs:
        cfg, clk, p, c = load(Path(a.data) / run)
        ts = (p["t_arrival_us"] - clk["perf_us"]) / 1e6 + clk["sched_s"]
        ph = cfg["sweep"]["phases_s"]
        seen = set()
        for cell in cfg["sweep"]["cells"]:
            key = (cell["speed"], int(cell["size"]))
            if cell["speed"] != a.speed or key in seen:
                continue
            seen.add(key)
            idx = np.flatnonzero((ts >= cell["t0"] + ph["settle"]) & (ts < cell["t0"] + sum(ph.values())))
            r = replay_cell(p, idx, cell["speed"], cell["size"], a.horizon_ms)
            r["run"] = run
            res.append(r)
            line = f"{run} {r['cell']:8s} 2T={r['twoT']:4.1f} locked={100 * r['struct_locked_share']:4.0f}% |"
            for name in ("twopoint", "quad6", "spline"):
                if name in r:
                    x = r[name]
                    line += (f" {name}: p50 ({x['p50'][0]:.1f},{x['p50'][1]:.1f}) p90 ({x['p90'][0]:.1f},{x['p90'][1]:.1f})"
                             f" in2T {100 * x['inside_2T']:5.1f}% cov {100 * x['coverage']:3.0f}% |")
            print(line)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
