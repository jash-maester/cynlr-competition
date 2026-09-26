"""Classical-tier grid evaluation -> reports/classical.md (+ .json).

    uv run python scripts/eval_classical.py                                   # full grid, both send schedules
    uv run python scripts/eval_classical.py --profiles nominal --cells 100,10 --names echo kalman_ca --paths 8
    uv run python scripts/eval_classical.py --clocks 5.5 --no-tuned --out reports/classical_defaults.md

Registry-driven (``chase.classical.registry``: echo, lead, poly, abg, kalman_ca, kalman_cj, imm, and spline /
hedge when importable), profiles x (speed, size) cells, ``--paths`` paths per cell with common random numbers
(cell seed = ``--seed`` + cell index, eval seeds >= 100000), one command per packet and/or on a client command
clock.  Per cell: mean / p95 Error %, pass rate (< 1 %) with a bootstrap 95 % CI, and the error budget
(junction share; misses split into timing / forecast / dither-clip using the twin's per-tick ground truth).
Tuned knobs come from ``configs/classical_tuned.yaml`` (``--no-tuned`` for the defaults).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from chase.classical import registry
from chase.classical.eval_grid import CellResult, markdown_table, run_grid

DEFAULT_CELLS = [(100, 10.0), (200, 50.0), (300, 25.0), (500, 10.0), (500, 100.0)]
DEFAULT_PROFILES = ["ideal", "nominal", "harsh"]


def best_table(results: list[CellResult]) -> str:
    """Best controller per (profile, cell) for every send schedule: one row per cell."""
    clocks = sorted({r.command_clock_ms for r in results}, key=lambda c: (c is not None, c or 0))
    hdr = ["profile", "speed", "size", "echo mean %"] + [
        f"best ({'packet' if c is None else f'{c:g} ms'})" for c in clocks]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    cells = sorted({(r.profile, r.speed, r.size) for r in results},
                   key=lambda k: (DEFAULT_PROFILES.index(k[0]) if k[0] in DEFAULT_PROFILES else 99, k[1], k[2]))
    for prof, speed, size in cells:
        row = [prof, str(speed), f"{size:g}"]
        echo = [r for r in results if (r.profile, r.speed, r.size) == (prof, speed, size) and r.name == "echo"]
        row.append(f"{np.mean([r.mean for r in echo]):.2f}" if echo else "-")
        for c in clocks:
            rs = [r for r in results if (r.profile, r.speed, r.size, r.command_clock_ms) == (prof, speed, size, c)
                  and r.name != "echo"]
            if not rs:
                row.append("-")
                continue
            b = min(rs, key=lambda r: (r.mean if np.isfinite(r.mean) else np.inf))
            row.append(f"**{b.name}** {b.mean:.2f} % (pass {100 * b.pass_rate:.0f} %, p95 {b.p95:.2f})")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--names", nargs="+", default=None, help="default: every available registry name")
    ap.add_argument("--profiles", nargs="+", default=DEFAULT_PROFILES)
    ap.add_argument("--cells", nargs="+", default=None, help="speed,size pairs")
    ap.add_argument("--paths", type=int, default=32)
    ap.add_argument("--seed", type=int, default=100_000)
    ap.add_argument("--clocks", nargs="+", default=["packet", "5.5"], help="'packet' and/or command clock ms")
    ap.add_argument("--max-inflight", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-tuned", action="store_true")
    ap.add_argument("--tuned", default=str(registry.TUNED_PATH))
    ap.add_argument("--out", default=str(REPO / "reports" / "classical.md"))
    args = ap.parse_args()
    if args.seed < 100_000:
        raise SystemExit("evaluation seeds must be >= 100000")
    names = args.names or registry.available()
    cells = DEFAULT_CELLS if args.cells is None else [(int(c.split(",")[0]), float(c.split(",")[1])) for c in args.cells]
    clocks = [None if c == "packet" else float(c) for c in args.clocks]
    tuned = None if args.no_tuned else (registry.load_tuned(args.tuned) or None)
    t0 = time.perf_counter()
    print(f"{len(names)} controllers x {len(args.profiles)} profiles x {len(cells)} cells x {len(clocks)} schedules, "
          f"{args.paths} paths/cell, tuned={'no' if tuned is None else args.tuned}", flush=True)
    results = run_grid(names, args.profiles, cells, n_paths=args.paths, seed=args.seed, command_clock_ms=clocks,
                       workers=args.workers, tuned=tuned, max_inflight=args.max_inflight)
    secs = time.perf_counter() - t0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json_path = out.with_suffix(".json")
    json_path.write_text(json.dumps([r.to_dict() for r in results], indent=1), encoding="utf-8")
    md = [
        f"# Classical tier — grid evaluation ({datetime.now(UTC).date().isoformat()})\n",
        (f"Controllers: {', '.join(names)} · profiles: {', '.join(args.profiles)} · cells (speed, size): "
         f"{', '.join(f'({s:g}, {z:g})' for s, z in cells)} · {args.paths} paths per cell · eval seed {args.seed} "
         f"(+ cell index; common random numbers per cell) · send schedules: "
         f"{', '.join('one command per packet' if c is None else f'client command clock {c:g} ms' for c in clocks)} "
         f"· in-flight guard {args.max_inflight} · knobs: {'defaults' if tuned is None else args.tuned} · "
         f"{secs:.0f} s on {args.workers} workers.\n"),
        ("Metric: the app's Error % per path (flagged UI ticks / ticks, from the twin's own counters); pass = Error % "
         "< 1 %, 95 % CI = percentile bootstrap over paths.  Error budget columns: `junction ±5` / `transient ±20` = "
         "share of flagged ticks within ±5 / ±20 ticks of a path boundary; misses split into `timing` (the active "
         "command was inside at the previous or next tick), `forecast` (inside at none of the three) and `dither/clip` "
         "(the controller's own estimate was inside, the dithered / clamped command was not); `H` = mean forecast "
         "horizon, `d̂` / `d` = estimated / true send→apply delay (ms), `skip` = sends withheld by the in-flight "
         "guard.\n"),
        "## Best controller per cell\n", best_table(results),
        "\n## Full table\n", markdown_table(results),
    ]
    out.write_text("\n".join(md), encoding="utf-8")
    print(best_table(results))
    print(f"wrote {out} and {json_path} ({secs:.0f} s)")


if __name__ == "__main__":
    main()
