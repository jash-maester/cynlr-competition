"""Steady-state run report from the online actor's logs (TCP only).

    uv run python scripts/online_steady_report.py data/online/fast101_base [data/online/steady_lead ...]

Per run: pooled error % per mode (echo / eval / train, from metrics.csv weighted by packets), error % and green
pace (px/s over distinct snapshots) per 5 minutes from the packet log, and misses split by green speed and axis.
Error % = share of packets with the ex or ey flag set.
"""
from __future__ import annotations

import argparse
import csv
import glob

import numpy as np
import pyarrow.parquet as pq

SPEED_BINS = ((0, 150), (150, 300), (300, 450), (450, 100000))


def report(run: str) -> dict:
    d = min(glob.glob(run + "/log/2*"))
    p = {k: np.asarray(v) for k, v in pq.read_table(d + "/packets.parquet").to_pydict().items()}
    t = p["t_arrival_us"] / 1e6
    rel = t - t[0]
    ex, ey = p["ex"].astype(bool), p["ey"].astype(bool)
    hit = ~ex & ~ey
    g = np.stack([p["gx"], p["gy"]], 1).astype(float)
    new = np.ones(len(g), bool)
    new[1:] = np.any(g[1:] != g[:-1], 1)
    ts, gs = t[new], g[new]
    step, dt = np.hypot(*np.diff(gs, axis=0).T), np.diff(ts)
    ok = dt < 0.2
    out: dict = {"run": run.rstrip("/").split("/")[-1], "packets": len(hit),
                 "error_pct": round(100 * (1 - hit.mean()), 2)}
    with open(run + "/metrics.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if float(r["packets"]) > 0]
    for mode in ("echo", "eval", "train"):
        rr = [r for r in rows if r["mode"] == mode]
        pk = sum(float(r["packets"]) for r in rr)
        h = sum(float(r["hit_pct"]) * float(r["packets"]) / 100 for r in rr)
        out[f"error_pct_{mode}"] = round(100 * (1 - h / pk), 2) if pk else None
    per5 = []
    for k in range(0, int(rel[-1]) + 1, 300):
        m = ok & (ts[1:] - t[0] >= k) & (ts[1:] - t[0] < k + 300)
        mp = (rel >= k) & (rel < k + 300)
        if mp.sum() > 1000:
            per5.append((k // 60, round(float(step[m].sum() / dt[m].sum()), 0), round(100 * (1 - hit[mp].mean()), 2)))
    out["per_5min_pace_error"] = per5
    v = np.zeros_like(gs)
    v[1:] = np.diff(gs, axis=0) / np.maximum(np.diff(ts), 1e-3)[:, None]
    spd = np.hypot(*v[np.cumsum(new) - 1].T)
    miss = ~hit
    out["by_speed"] = [(lo, hi, round(100 * float(((spd >= lo) & (spd < hi)).mean()), 1),
                        round(100 * float(ex[(spd >= lo) & (spd < hi)].mean()), 2),
                        round(100 * float(ey[(spd >= lo) & (spd < hi)].mean()), 2),
                        round(100 * float(miss[(spd >= lo) & (spd < hi)].sum() / max(miss.sum(), 1)), 1))
                       for lo, hi in SPEED_BINS]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    for run in a.runs:
        r = report(run)
        print(f"== {r['run']}: {r['packets']} packets, error {r['error_pct']} % "
              f"(train {r['error_pct_train']}, eval {r['error_pct_eval']}, echo {r['error_pct_echo']})")
        print("   per 5 min (min, pace px/s, error %):", r["per_5min_pace_error"])
        print("   green speed px/s | share of packets % | miss x % | miss y % | share of misses %")
        for lo, hi, sh, mx, my, sm in r["by_speed"]:
            print(f"   {lo:4d}-{hi if hi < 100000 else 'inf':>5} | {sh:5.1f} | {mx:5.2f} | {my:5.2f} | {sm:5.1f}")


if __name__ == "__main__":
    main()
