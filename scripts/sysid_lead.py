"""System identification from a run's logs (TCP only): the effective scoring lag tau of the green snapshot and the
tolerance 2T, found as the pair whose predicted per-axis hit flags agree best with the app's flags.

    predicted hit on an axis  <=>  | cmd - (g_snap + v * tau) - off | < 2T

cmd = the last command sent before the packet (the app applies it within ~10 ms), g_snap = the packet's green
snapshot, v = snapshot velocity from the last two distinct snapshots, off = size offset (8 px at size 50).

    uv run python scripts/sysid_lead.py data/online/adapt_A_clean --from 0 --to 480
"""
from __future__ import annotations

import argparse
import glob

import numpy as np
import pyarrow.parquet as pq


def load(run: str):
    d = min(glob.glob(f"{run}/log/2*"))
    p = {k: np.asarray(v) for k, v in pq.read_table(d + "/packets.parquet").to_pydict().items()}
    c = {k: np.asarray(v) for k, v in pq.read_table(d + "/commands.parquet").to_pydict().items()}
    m = c["kind"] == "P"
    return p, {k: v[m] for k, v in c.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--from", dest="t0", type=float, default=0.0, help="s from the first packet")
    ap.add_argument("--to", dest="t1", type=float, default=1e9)
    ap.add_argument("--off", type=float, default=8.0)
    ap.add_argument("--tt", default="20:60:1", help="2T grid lo:hi:step in px (use 0.5:12:0.25 for slow speeds)")
    ap.add_argument("--tau-max-ms", type=float, default=200.0)
    a = ap.parse_args()
    p, c = load(a.run)
    tp = p["t_arrival_us"] / 1e6
    rel = tp - tp[0]
    # distinct snapshots and their velocity (px/s)
    g = np.stack([p["gx"], p["gy"]], 1).astype(float)
    new = np.ones(len(g), bool)
    new[1:] = np.any(g[1:] != g[:-1], axis=1)
    idx = np.flatnonzero(new)
    last = np.maximum.accumulate(np.where(new, np.arange(len(g)), 0))
    prev_snap = np.zeros(len(g), int)
    order = np.searchsorted(idx, last)
    prev_snap = idx[np.maximum(order - 1, 0)]
    dt = tp[last] - tp[prev_snap]
    v = np.where(dt[:, None] > 0.005, (g[last] - g[prev_snap]) / np.maximum(dt, 1e-3)[:, None], 0.0)
    j = np.searchsorted(c["t_send_us"], p["t_arrival_us"] - 10_000) - 1   # command sent >= 10 ms before the packet
    ok = (j >= 0) & (rel >= a.t0) & (rel < a.t1) & (np.linalg.norm(v, axis=1) < 2000)
    cmd = np.stack([c["a"][np.maximum(j, 0)], c["b"][np.maximum(j, 0)]], 1).astype(float)
    hx, hy = ~p["ex"].astype(bool), ~p["ey"].astype(bool)
    speed = np.linalg.norm(v[ok], axis=1)
    print(f"packets {ok.sum()}, hit x {hx[ok].mean():.3f} y {hy[ok].mean():.3f}, green speed p50 {np.median(speed):.0f} px/s")
    best = None
    tlo, thi, tst = (float(x) for x in a.tt.split(":"))
    for tau in np.arange(0, a.tau_max_ms / 1000 + 1e-9, 0.01):
        e = cmd[ok] - (g[ok] + v[ok] * tau) - a.off
        for tt in np.arange(tlo, thi + 1e-9, tst):
            agree = (((np.abs(e[:, 0]) < tt) == hx[ok]).mean() + ((np.abs(e[:, 1]) < tt) == hy[ok]).mean()) / 2
            if best is None or agree > best[0]:
                best = (agree, tau, tt)
    print(f"best: tau = {best[1]*1000:.0f} ms, 2T = {best[2]:.0f} px, flag agreement {best[0]*100:.1f} %")
    for tau in (0.0, 0.04, 0.08, 0.12):
        e = cmd[ok] - (g[ok] + v[ok] * tau) - a.off
        tt = best[2]
        agree = (((np.abs(e[:, 0]) < tt) == hx[ok]).mean() + ((np.abs(e[:, 1]) < tt) == hy[ok]).mean()) / 2
        print(f"  tau {tau*1000:4.0f} ms: agreement {agree*100:.1f} %, |e| p50 {np.median(np.abs(e)):.1f} px")


if __name__ == "__main__":
    main()
