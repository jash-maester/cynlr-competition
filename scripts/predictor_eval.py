"""Offline evaluation of green predictors on live logs (TCP only): how well does each predict the next snapshot?

    uv run python scripts/predictor_eval.py data/online/slow_500_s50 data/online/row500_scaled data/online/steady_lead

The live app scores the blue against the green's *current* position; the packet carries a snapshot that is
40-70 ms old and refreshes every ~50 ms. A sub-pixel tolerance (speed 500: 2T = 0.8-4 px) therefore needs a
forecast of where the green is now, not where it was. Proxy target: at each new distinct snapshot k (time = its
first packet's arrival), fit on snapshots <= k and forecast snapshot k+1 at its arrival time. Reported per method:
per-axis |error| p50 / p90 / p99 (px) and the share of forecasts within 1, 2 and 4 px (the speed-500 tolerances).

Methods: hold (last snapshot, what a zero-lead echo uses), the live agent's lead (velocity from the last two
snapshots), and the repo's classical predictors (chase/classical/filters.py): second-order lead, least-squares
polynomials, alpha-beta-gamma, Kalman CA / CJ and IMM.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chase.classical.filters import (  # noqa: E402
    AlphaBetaGammaPredictor,
    IMMPredictor,
    KalmanPredictor,
    LeadPredictor,
    PolyPredictor,
)


def snapshots(run: str) -> tuple[np.ndarray, np.ndarray]:
    ts, gs = [], []
    for d in sorted(glob.glob(run + "/log/2*")):
        p = pq.read_table(d + "/packets.parquet").to_pydict()
        t = np.asarray(p["t_arrival_us"]) / 1000.0
        g = np.stack([p["gx"], p["gy"]], 1).astype(float)
        new = np.ones(len(g), bool)
        new[1:] = np.any(g[1:] != g[:-1], 1)
        ts.append(t[new])
        gs.append(g[new])
    return np.concatenate(ts), np.concatenate(gs)


class Hold:
    def update(self, t, pos):
        self.p = np.asarray(pos, float)

    def forecast(self, dt):
        return self.p, None


class TwoPoint:
    """The live agent's lead: velocity from the last two distinct snapshots."""

    def __init__(self):
        self.prev = None
        self.cur = None

    def update(self, t, pos):
        self.prev, self.cur = self.cur, (t, np.asarray(pos, float))

    def forecast(self, dt):
        if self.prev is None:
            return self.cur[1], None
        v = (self.cur[1] - self.prev[1]) / max(self.cur[0] - self.prev[0], 1e-3)
        return self.cur[1] + v * dt, None


METHODS = {
    "hold": Hold,
    "lead2pt (live)": TwoPoint,
    "lead order 2": lambda: LeadPredictor(order=2),
    "poly d2 w4": lambda: PolyPredictor(degree=2, window=4),
    "poly d2 w6": lambda: PolyPredictor(degree=2, window=6),
    "poly d3 w6": lambda: PolyPredictor(degree=3, window=6),
    "abg": lambda: AlphaBetaGammaPredictor(),
    "kalman ca": lambda: KalmanPredictor(model="ca", q_rel=0.3),
    "kalman cj": lambda: KalmanPredictor(model="cj", q_rel=0.3),
    "imm": lambda: IMMPredictor(),
}


def evaluate(ts: np.ndarray, gs: np.ndarray, gap_ms: float = 200.0) -> dict:
    res = {}
    for name, mk in METHODS.items():
        m = mk()
        errs = []
        for k in range(len(ts) - 1):
            if k > 0 and ts[k] - ts[k - 1] > gap_ms:  # a pause (HOLD, probe, run gap): restart the predictor
                m = mk()
            m.update(float(ts[k]), gs[k])
            if k < 8 or ts[k + 1] - ts[k] > gap_ms:
                continue
            f, _ = m.forecast(float(ts[k + 1] - ts[k]))
            errs.append(np.abs(np.asarray(f) - gs[k + 1]))
        e = np.asarray(errs)
        both = e.max(1)
        res[name] = {"p50": np.percentile(e, 50, axis=0), "p90": np.percentile(e, 90, axis=0),
                     "p99": np.percentile(e, 99, axis=0), "within1": (both <= 1).mean(), "within2": (both <= 2).mean(),
                     "within4": (both <= 4).mean(), "n": len(e)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    for run in a.runs:
        ts, gs = snapshots(run)
        dt = np.diff(ts)
        step = np.hypot(*np.diff(gs, axis=0).T)
        ok = dt < 200
        print(f"== {Path(run).name}: {len(ts)} snapshots, interval p50 {np.median(dt[ok]):.0f} ms, "
              f"step p50 {np.median(step[ok]):.1f} px")
        print(f"   {'method':16s} | |err| p50 x/y | p90 x/y     | p99 x/y       | <=1px  <=2px  <=4px (both axes)")
        for name, r in evaluate(ts, gs).items():
            print(f"   {name:16s} | {r['p50'][0]:4.1f} {r['p50'][1]:4.1f}   | {r['p90'][0]:4.1f} {r['p90'][1]:4.1f}   "
                  f"| {r['p99'][0]:5.1f} {r['p99'][1]:5.1f}   | {100*r['within1']:5.1f}  {100*r['within2']:5.1f}  "
                  f"{100*r['within4']:5.1f}")


if __name__ == "__main__":
    main()
