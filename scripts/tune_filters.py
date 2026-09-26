"""Tune the few knobs of each filter controller per timing profile -> configs/classical_tuned.yaml.

    uv run python scripts/tune_filters.py                          # all filters x {ideal, nominal, harsh}
    uv run python scripts/tune_filters.py --names kalman_ca imm --profiles nominal --trials 16 --workers 8

Random search (seeded, trial 0 = the defaults) over each filter's search space (``SPACES``) plus the shared
wrapper knobs (``COMMON``); every trial is scored on the same tuning cells with training seeds (< 100000,
common random numbers across trials) as the mean over cells of the mean per-path Error % — the app's metric —
on the 5.5 ms command clock (the send schedule the live client uses; ``--clock packet`` tunes per packet).
The best trial per (filter, profile) is written as ``{name: {profile: {knob: value}}}`` with a ``_meta``
section (objective per trial, cells, seeds) so the choice is auditable; ``registry.make(name, profile=...,
tuned=...)`` merges the knobs under explicit keyword arguments.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from chase.classical.eval_grid import run_cell

DEFAULT_CELLS = [(100, 10.0), (200, 50.0), (300, 25.0), (500, 100.0)]
DEFAULT_NAMES = ["lead", "poly", "abg", "kalman_ca", "kalman_cj", "imm"]
DEFAULT_PROFILES = ["ideal", "nominal", "harsh"]

# shared wrapper knobs (FilterController)
COMMON = {
    "aim_frac": [0.3, 0.5, 0.7],
    "gate_px": [4.0, 6.0, 10.0, 16.0],
    "restart": ["midpoint", "zero"],
    "mixture": [(1, 1), (4, 4)],          # (n_delay_q, n_hold_q)
}
# per-filter knobs: list -> uniform choice; ("log", lo, hi) -> log-uniform; ("uni", lo, hi) -> uniform
SPACES = {
    "lead": {"order": [1, 2]},
    "poly": {"degree": [2, 3], "window": [4, 5, 6, 8, 10]},
    "abg": {"alpha": ("uni", 0.3, 0.9), "beta": ("uni", 0.05, 0.5), "gamma": ("uni", 0.0, 0.1)},
    # process noise as a fraction of the per-sample displacement |v|·39 ms (speed-adaptive, see filters.py)
    "kalman_ca": {"q_rel": ("log", 0.005, 0.3), "r_px": [0.3, 0.6, 1.0], "r_time_ms": [0.8, 1.6, 2.5]},
    "kalman_cj": {"q_rel": ("log", 0.001, 0.05), "r_px": [0.3, 0.6, 1.0], "r_time_ms": [0.8, 1.6, 2.5]},
    "imm": {"q_ca": ("log", 0.005, 0.2), "q_cj": ("log", 0.001, 0.03), "q_high": ("log", 0.1, 1.0),
            "p_stay": [0.8, 0.9, 0.97]},
}


def _draw(rng: np.random.Generator, spec):
    if isinstance(spec, list):
        return spec[int(rng.integers(len(spec)))]
    kind, lo, hi = spec
    if kind == "log":
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return float(rng.uniform(lo, hi))


def sample_knobs(name: str, rng: np.random.Generator) -> dict:
    kn = {k: _draw(rng, v) for k, v in SPACES[name].items()}
    if name == "imm":
        kn = {"q_rel": [kn.pop("q_ca"), kn.pop("q_cj"), kn.pop("q_high")], **kn}
    for k, v in COMMON.items():
        d = _draw(rng, v)
        if k == "mixture":
            kn["n_delay_q"], kn["n_hold_q"] = int(d[0]), int(d[1])
        else:
            kn[k] = d
    return _plain(kn)


def _plain(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.floating, float)):
            out[k] = round(float(v), 4)
        elif isinstance(v, (np.integer, int)) and not isinstance(v, bool):
            out[k] = int(v)
        elif isinstance(v, (list, tuple)):
            out[k] = [round(float(x), 4) for x in v]
        else:
            out[k] = v
    return out


def _job(args):
    name, profile, trial, knobs, cells, seed, n_paths, clock = args
    means = []
    for ci, (speed, size) in enumerate(cells):
        r = run_cell(name, profile, speed, size, n_paths=n_paths, seed=seed + ci, command_clock_ms=clock,
                     ctrl_kw=knobs)
        means.append(r.mean)
    return name, profile, trial, knobs, float(np.mean(means)), [round(m, 3) for m in means]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--names", nargs="+", default=DEFAULT_NAMES)
    ap.add_argument("--profiles", nargs="+", default=DEFAULT_PROFILES)
    ap.add_argument("--cells", nargs="+", default=None, help="speed,size pairs (default: 100,10 200,50 300,25 500,100)")
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--paths", type=int, default=6, help="paths per cell per trial")
    ap.add_argument("--seed", type=int, default=1000, help="tuning cell seed (< 100000; training seeds)")
    ap.add_argument("--search-seed", type=int, default=0)
    ap.add_argument("--clock", default="5.5", help="command clock ms, or 'packet'")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(REPO / "configs" / "classical_tuned.yaml"))
    ap.add_argument("--no-merge", action="store_true",
                    help="overwrite the output instead of updating only the (filter, profile) entries tuned now")
    args = ap.parse_args()
    if args.seed >= 100_000:
        raise SystemExit("tuning seeds must be < 100000 (eval seeds are >= 100000)")
    cells = DEFAULT_CELLS if args.cells is None else [(int(c.split(",")[0]), float(c.split(",")[1])) for c in args.cells]
    clock = None if args.clock == "packet" else float(args.clock)
    jobs = []
    for name in args.names:
        for profile in args.profiles:
            rng = np.random.default_rng([args.search_seed, zlib.crc32(name.encode()), zlib.crc32(profile.encode())])
            for trial in range(args.trials):
                knobs = {} if trial == 0 else sample_knobs(name, rng)
                jobs.append((name, profile, trial, knobs, cells, args.seed, args.paths, clock))
    t0 = time.perf_counter()
    print(f"{len(jobs)} trials x {len(cells)} cells x {args.paths} paths on {args.workers} workers ...", flush=True)
    if args.workers <= 1:
        results = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(_job, jobs, chunksize=1))
    best: dict[str, dict[str, dict]] = {}
    meta: dict[str, dict] = {"cells": [list(c) for c in cells], "seed": args.seed, "paths": args.paths,
                             "clock": args.clock, "trials": args.trials, "objective": "mean over cells of mean Error %",
                             "results": {}}
    for name, profile, trial, knobs, obj, per_cell in sorted(results, key=lambda r: (r[0], r[1], r[4])):
        meta["results"].setdefault(name, {}).setdefault(profile, []).append(
            {"trial": trial, "objective": round(obj, 3), "per_cell": per_cell, "knobs": copy.deepcopy(knobs)})
        if profile not in best.setdefault(name, {}):
            best[name][profile] = copy.deepcopy(knobs)
            default = next(r for r in results if r[0] == name and r[1] == profile and r[2] == 0)
            print(f"{name:10s} {profile:8s} best {obj:6.2f} % (default {default[4]:6.2f} %) trial {trial:2d} {knobs}")
    out = {**best, "_meta": meta}
    if not args.no_merge and Path(args.out).exists():
        old = yaml.safe_load(Path(args.out).read_text()) or {}
        old_meta = old.pop("_meta", {}) or {}
        for name, per_prof in old.items():
            out.setdefault(name, {})
            for prof, knobs in per_prof.items():
                out[name].setdefault(prof, knobs)
        for name, per_prof in (old_meta.get("results") or {}).items():
            for prof, trials in per_prof.items():
                meta["results"].setdefault(name, {}).setdefault(prof, trials)
        meta["merged_from"] = {k: v for k, v in old_meta.items() if k != "results"}
        out = {k: v for k, v in out.items() if k != "_meta"}
        out["_meta"] = meta
    Path(args.out).write_text(yaml.safe_dump(out, sort_keys=False, default_flow_style=None), encoding="utf-8")
    print(f"wrote {args.out} in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
