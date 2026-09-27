"""Exploration-decay tuning report: per run, the error and the recovery after each blind 'C' size change.

    uv run python scripts/online_tune_report.py data/online/tune_decay_off data/online/tune_decay_10 ...

Clock: the actor logs a `clock` event (perf_us, sched_s) at start; packet times (perf-counter us) map to the
schedule clock as sched = (t_us - perf_us) / 1e6 + sched_s.

Per size change at schedule time t0 (from the `perturb_start` config events):
* pre      - hit % in the 60 s before t0,
* first10  - hit % in the first 10 s after t0,
* t90      - s after t0 until the 10 s rolling hit rate reaches 90 % of `pre` and holds for 10 s (None: not within
             the block); `dec90` the decisions (distinct commands) in that span,
* last60   - hit % in the last 60 s before the next change (the settled level).
Overall: error % of the whole run and of the first 3 min (before any change).
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np
import pyarrow.parquet as pq


def rolling(t: np.ndarray, h: np.ndarray, a: float, b: float, win: float = 10.0, step: float = 0.5):
    xs = np.arange(a, b, step)
    lo, hi = np.searchsorted(t, xs - win), np.searchsorted(t, xs)
    c = np.concatenate([[0], np.cumsum(h)])
    n = hi - lo
    return xs, np.where(n > 0, (c[hi] - c[lo]) / np.maximum(n, 1), np.nan)


def analyse(run: str) -> dict:
    with open(run + "/events.jsonl", encoding="utf-8") as f:
        ev = [json.loads(line) for line in f]
    clk = [e for e in ev if e["kind"] == "clock"]
    if not clk:
        raise SystemExit(f"{run}: no clock event (run predates the clock anchor)")
    perf_us, sched0 = clk[-1]["perf_us"], clk[-1]["sched_s"]
    d = min(glob.glob(run + "/log/2*"))
    p = {k: np.asarray(v) for k, v in pq.read_table(d + "/packets.parquet").to_pydict().items()}
    c = {k: np.asarray(v) for k, v in pq.read_table(d + "/commands.parquet").to_pydict().items()}
    tp = (p["t_arrival_us"] - perf_us) / 1e6 + sched0
    hit = (~p["ex"].astype(bool)) & (~p["ey"].astype(bool))
    m = c["kind"] == "P"
    tc = (c["t_send_us"][m] - perf_us) / 1e6 + sched0
    chg = np.ones(len(tc), bool)
    chg[1:] = (np.diff(c["a"][m]) != 0) | (np.diff(c["b"][m]) != 0)
    tdec = tc[chg]
    changes = sorted((e["t_s"], e.get("size"), e.get("speed")) for e in ev
                     if e["kind"] == "perturb_start" and e.get("type") == "config")
    ends = [x[0] for x in changes[1:]] + [tp[-1]]
    out = {"run": run.rstrip("/").split("/")[-1], "error_pct": round(100 * (1 - hit.mean()), 2)}
    first = tp < (changes[0][0] if changes else tp[-1])
    out["error_pct_before_changes"] = round(100 * (1 - hit[first].mean()), 2)
    blocks = []
    for (t0, size, speed), t1 in zip(changes, ends):
        def rate(a, b):
            s = (tp >= a) & (tp < b)
            return float(hit[s].mean()) if s.any() else float("nan")
        pre = rate(t0 - 60, t0)
        xs, rr = rolling(tp, hit, t0 + 10, t1)
        ok = rr >= 0.9 * pre
        t90 = None
        for i in range(len(xs)):
            if i + 20 <= len(xs) and ok[i:i + 20].all():   # holds 10 s (20 steps of 0.5 s)
                t90 = float(xs[i] - 10 - t0)
                break
        dec = int(np.searchsorted(tdec, t0 + t90) - np.searchsorted(tdec, t0)) if t90 is not None else None
        blocks.append({"t0": round(t0), "size": size, "pre": round(100 * pre, 1),
                       "first10": round(100 * rate(t0, t0 + 10), 1), "t90_s": None if t90 is None else round(t90, 1),
                       "dec90": dec, "last60": round(100 * rate(t1 - 60, t1), 1)})
    out["blocks"] = blocks
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    res = [analyse(r) for r in a.runs]
    for r in res:
        print(f"== {r['run']}: error {r['error_pct']} % (first 3 min, before changes: {r['error_pct_before_changes']} %)")
        print("   t0  size | pre % | first 10 s % | t90 s | decisions | last 60 s %")
        for b in r["blocks"]:
            print(f"   {b['t0']:4d} {b['size']:5.0f} | {b['pre']:5.1f} | {b['first10']:5.1f} | {b['t90_s']} | {b['dec90']} | {b['last60']:5.1f}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
