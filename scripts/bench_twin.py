"""Benchmark VecTwin.next_packet throughput (packets/s) with a random command per packet.

    uv run python scripts/bench_twin.py                     # B=64 and B=256, profiles ideal/nominal/harsh
    uv run python scripts/bench_twin.py --B 64 --profile harsh --packets 3000 --cprofile
"""
from __future__ import annotations

import argparse
import cProfile
import pstats
import time

import numpy as np

from chase.sim.core import VecTwin, load_spec
from chase.sim.timing import load_profiles


def run(B: int, profile: dict, n_calls: int, seed: int = 0) -> tuple[float, dict]:
    tw = VecTwin(B, load_spec(), profile, seed=seed)
    pol = np.random.default_rng(seed)
    for _ in range(20):  # warm-up
        p = tw.next_packet()
        tw.send_command(pol.integers(0, 1600, B), pol.integers(0, 1200, B), p.t_us + tw.client_delay_us())
    t0 = time.perf_counter()
    for _ in range(n_calls):
        p = tw.next_packet()
        tw.send_command(pol.integers(0, 1600, B), pol.integers(0, 1200, B), p.t_us + tw.client_delay_us())
    dt = time.perf_counter() - t0
    stats = {
        "sim_s_per_env": float(tw.t_now.mean() / 1e6),
        "ticks": int(tw.n_ticks_total.sum()),
        "stalls": int(tw.n_stalls.sum()),
        "drops": int(tw.n_pkts_dropped.sum()),
        "paths": int(tw.path_id.sum()),
    }
    return B * n_calls / dt, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, nargs="*", default=[64, 256])
    ap.add_argument("--profile", nargs="*", default=["ideal", "nominal", "harsh"])
    ap.add_argument("--packets", type=int, default=2000, help="next_packet() calls per run")
    ap.add_argument("--cprofile", action="store_true", help="profile the first (B, profile) combination")
    args = ap.parse_args()
    profiles = load_profiles()
    if args.cprofile:
        B, name = args.B[0], args.profile[0]
        pr = cProfile.Profile()
        pr.enable()
        rate, _ = run(B, profiles[name], args.packets)
        pr.disable()
        print(f"{name} B={B}: {rate:,.0f} packets/s")
        pstats.Stats(pr).sort_stats("tottime").print_stats(25)
        return
    print(f"{'profile':8s} {'B':>4s} {'packets/s':>12s}  sim-s/env  ticks  stalls  drops  paths")
    for name in args.profile:
        for B in args.B:
            rate, st = run(B, profiles[name], args.packets)
            print(f"{name:8s} {B:4d} {rate:12,.0f}  {st['sim_s_per_env']:8.2f}  {st['ticks']:6d}  "
                  f"{st['stalls']:6d}  {st['drops']:5d}  {st['paths']:5d}")


if __name__ == "__main__":
    main()
