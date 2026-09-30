"""Speed-500 error audit: reconstruct the live green from later snapshots and split each miss into its causes.

    uv run python scripts/speed500_audit.py rep_inf_s21 rep_inf_s23 --speed 500

The packet's green is a snapshot; the app scores against the live green. A snapshot first seen at time t_s shows
the green's position at t_s - delta, so interpolating the snapshots at their first-arrival times shifted by delta
gives the live position at any past time (an oracle only available offline). delta is chosen per cell by maximising
the agreement of the scoring model  hit <=> |blue - live - off| < 2T  (per axis, blue = the displayed blue from bytes
8-9) with the app's flags. Then, per packet and axis, the displayed blue's error against the live target splits into
    prediction  = (our intended target at send time) - live       [lead / predictor error]
    app lag     = displayed blue - newest command sent            [the app shows an older command]
    residual    = newest command - intended target                [SAC residual + rounding]
and counterfactual hit rates show what each fix would buy.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chase.online.reward import tolerance_T


def load(run: Path):
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    with open(run / "events.jsonl", encoding="utf-8") as f:
        clk = next(e for e in (json.loads(line) for line in f) if e["kind"] == "clock")
    ds = [d for d in sorted(glob.glob(str(run / "log" / "2*"))) if Path(d, "packets.parquet").exists()]
    p = {k: np.concatenate([np.asarray(pq.read_table(Path(d, "packets.parquet")).column(k)) for d in ds])
         for k in ("t_arrival_us", "gx", "gy", "f8", "f9", "ex", "ey")}
    c = {k: np.concatenate([np.asarray(pq.read_table(Path(d, "commands.parquet")).column(k)) for d in ds])
         for k in ("t_send_us", "kind", "a", "b")}
    m = c["kind"] == "P"
    c = {k: v[m] for k, v in c.items()}
    return cfg, clk, p, c


def audit_cell(p, c, sel, speed, size, deltas=np.arange(0, 121, 5)):
    t = p["t_arrival_us"].astype(float) / 1000.0            # ms
    g = np.stack([p["gx"], p["gy"]], 1).astype(float)
    new = np.r_[True, np.any(g[1:] != g[:-1], 1)]
    ts, gs = t[new], g[new]                                  # snapshots at their first arrival
    idx = np.flatnonzero(sel)
    off = round(0.56 * size) - 20
    twoT = 2.0 * tolerance_T(speed, size)
    f = np.stack([p["f8"][idx], p["f9"][idx]], 1).astype(float)
    gi = g[idx]
    j = np.searchsorted(c["t_send_us"], p["t_arrival_us"][idx]) - 1
    cmd_new = np.stack([c["a"][j], c["b"][j]], 1).astype(float)
    # displayed blue: bytes 8-9 are |g - blue|; the sign nearest the newest command
    disp = np.where(np.abs(gi + f - cmd_new) <= np.abs(gi - f - cmd_new), gi + f, gi - f)
    hit = np.stack([~p["ex"][idx].astype(bool), ~p["ey"][idx].astype(bool)], 1)
    best = None
    for dl in deltas:
        live = np.stack([np.interp(t[idx], ts - dl, gs[:, a]) for a in (0, 1)], 1)
        agree = ((np.abs(disp - live - off) < twoT) == hit).mean()
        if best is None or agree > best[0]:
            best = (agree, dl, live)
    agree, dl, live = best
    # intended target at the newest command's send time: our predicted green + offset (lead), approximated by the
    # command minus nothing -> use the live position at send time for the prediction error of that command
    t_send = c["t_send_us"][j].astype(float) / 1000.0
    live_send = np.stack([np.interp(t_send, ts - dl, gs[:, a]) for a in (0, 1)], 1)
    e_disp = disp - live - off                             # what the app scores
    e_newest = cmd_new - live - off                        # if the app showed our newest command
    e_newest_at_send = cmd_new - live_send - off           # newest command vs where the green was when we sent it
    hr = lambda e: float((np.abs(e) < twoT).all(1).mean())
    v = np.hypot(*np.diff(gs, axis=0).T) / np.maximum(np.diff(ts), 1e-3) * 1000.0
    return {"cell": f"{speed}/{size}", "twoT": twoT, "n": len(idx), "delta_ms": float(dl),
            "model_agree": float(agree), "hit_actual": float(hit.all(1).mean()),
            "hit_model": hr(e_disp), "hit_if_newest_cmd": hr(e_newest),
            "err_p50": [float(x) for x in np.median(np.abs(e_disp), 0)],
            "err_p90": [float(x) for x in np.percentile(np.abs(e_disp), 90, 0)],
            "bias": [float(x) for x in np.mean(e_disp, 0)],
            "sd": [float(x) for x in np.std(e_disp, 0)],
            "app_lag_px_p50": float(np.median(np.abs(disp - cmd_new))),
            "motion_during_send_to_score_px_p50": float(np.median(np.hypot(*(live - live_send).T))),
            "e_newest_at_send_p50": float(np.median(np.abs(e_newest_at_send))),
            "pace_px_s": float(np.median(v[(v > 0) & (v < 3000)])),
            "cmd_age_ms_p50": float(np.median(t[idx] - t_send))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--speed", type=int, default=500)
    ap.add_argument("--data", default="data/online")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    out = []
    for run in a.runs:
        cfg, clk, p, c = load(Path(a.data) / run)
        ts = (p["t_arrival_us"] - clk["perf_us"]) / 1e6 + clk["sched_s"]
        ph = cfg["sweep"]["phases_s"]
        seen = set()
        for cell in cfg["sweep"]["cells"]:
            key = (cell["speed"], int(cell["size"]))
            if cell["speed"] != a.speed and a.speed != 0 or key in seen:
                continue
            seen.add(key)
            t0 = cell["t0"] + ph["settle"] + ph["train"]
            sel = (ts >= t0) & (ts < t0 + ph["eval"])
            if sel.sum() < 500:
                continue
            r = audit_cell(p, c, sel, cell["speed"], int(cell["size"]))
            r["run"] = run
            out.append(r)
            print(f"{run:14s} {r['cell']:8s} 2T={r['twoT']:4.1f} delta={r['delta_ms']:3.0f}ms agree={100*r['model_agree']:5.1f}% "
                  f"hit={100*r['hit_actual']:5.1f}% model={100*r['hit_model']:5.1f}% if-newest-cmd={100*r['hit_if_newest_cmd']:5.1f}% "
                  f"|err| p50=({r['err_p50'][0]:.1f},{r['err_p50'][1]:.1f}) p90=({r['err_p90'][0]:.1f},{r['err_p90'][1]:.1f}) "
                  f"bias=({r['bias'][0]:+.1f},{r['bias'][1]:+.1f}) sd=({r['sd'][0]:.1f},{r['sd'][1]:.1f}) "
                  f"cmd-age={r['cmd_age_ms_p50']:.0f}ms app-lag={r['app_lag_px_p50']:.1f}px pace={r['pace_px_s']:.0f}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
