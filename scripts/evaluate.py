"""Unified grid evaluation: classical controllers, the oracle and trained SAC runs on the same cells with common
random numbers -> ``reports/results/<tag>.json`` (raw per-path Error %) + ``reports/results/<tag>.md`` (tables).

    uv run python scripts/evaluate.py --methods echo lead hedge oracle sac:runs/<run_id> --profiles nominal \\
        --cells 200,50 100,10 --paths 32 --tag smoke
    uv run python scripts/evaluate.py --methods lead abg oracle sac:runs/a,runs/b,runs/c --baseline lead \\
        --profiles ideal nominal vm harsh ood --paths 96 --workers 4 --tag full

Methods (``chase/eval/NOTES_eval.md``): a classical registry name runs through the classical grid evaluator
(``eval_grid.run_cell``, in-flight guard, exactly ``reports/classical.md``); ``env:<name>`` runs the same
controller inside ``ChaseEnv``; ``oracle`` is the twin's ground-truth base; ``sac:runs/<id>[,runs/<id2>...]``
loads each run's ``config.yaml`` + checkpoint (deterministic actions, frozen normaliser) and also scores its
base alone (``base:`` rows) in the same env; several seeds of one config are summarised as mean ± std.
Cell seed = ``--seed`` + cell index (>= 100000, never used in training); every method in a cell sees the same
paths, so ``--baseline`` differences are paired bootstraps.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from chase.classical.eval_grid import CellResult, markdown_table
from chase.eval.harness import (
    DEFAULT_CELLS,
    by_cell,
    headline_table,
    paired_table,
    parse_methods,
    run_grid,
    save_results,
)


def parse_cells(tokens) -> list[tuple[int, float]]:
    if not tokens:
        return list(DEFAULT_CELLS)
    out = []
    for c in tokens:
        s, z = c.split(",")
        out.append((int(s), float(z)))
    return out


def write_report(path: Path, results: list[CellResult], meta: dict, baseline: str | None, n_boot: int) -> None:
    profiles = list(dict.fromkeys(r.profile for r in results))
    head = [f"# Evaluation `{meta['tag']}` ({datetime.now(UTC).date().isoformat()})\n",
            (f"Methods: {', '.join(meta['methods'])} · profiles: {', '.join(profiles)} · cells (speed, size): "
             f"{', '.join(f'({s:g}, {z:g})' for s, z in meta['cells'])} · {meta['paths']} paths per cell · eval seed "
             f"{meta['seed']} (+ cell index; common random numbers per cell) · command clock "
             f"{'packet' if meta['command_clock_ms'] is None else f'{meta['command_clock_ms']:g} ms'} · checkpoint "
             f"`{meta['ckpt']}.pt` · {meta['seconds']:.0f} s on {meta['workers']} worker(s).\n"),
            ("Metric: the app's Error % per path (flagged UI ticks / ticks, the twin's own counter); pass = Error % "
             "< 1 %; 95 % CI = percentile bootstrap over paths.  Classical names run through the classical grid "
             "evaluator (client-side in-flight guard, as `reports/classical.md`); `env:`, `oracle`, `sac:` and "
             f"`base:` rows run inside `ChaseEnv` ({meta.get('env_guard', 'one command per clock slot')}); "
             "`base:` = the SAC run's base controller alone in that env (a = 0); SAC labels are "
             "`sac:<tag>@<train speed>x<train size>/seed<k>`.  Error budget columns as in `reports/classical.md`: "
             "`junction ±5` / `transient ±20` = share of flagged ticks near a path boundary; misses split into "
             "`timing` / `forecast` / `dither/clip`; `H` = forecast horizon, `d̂` / `d` = estimated / true "
             "send→apply delay (ms), `skip` = sends withheld by the guard.\n")]
    body = ["## Headline\n"]
    for p in (["nominal"] if "nominal" in profiles else []) + [p for p in profiles if p != "nominal"]:
        body.append(headline_table(results, p))
    if baseline:
        body += ["\n## Paired differences\n", paired_table(results, baseline, n_boot=n_boot)]
    body.append("\n## Full tables\n")
    for p in profiles:
        rows = [r for c in by_cell(results, p) for r in c.rows]
        body += [f"\n### {p}\n", markdown_table(rows)]
    path.write_text("\n".join(head + body), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--profiles", nargs="+", default=["nominal"])
    ap.add_argument("--cells", nargs="+", default=None, help="speed,size pairs (default: the 5 report cells)")
    ap.add_argument("--paths", type=int, default=96)
    ap.add_argument("--seed", type=int, default=100_000)
    ap.add_argument("--command-clock", default="5.5", help="ms, or 'packet' for one command per packet")
    ap.add_argument("--baseline", default=None, help="method label for the paired differences (e.g. lead)")
    ap.add_argument("--ckpt", choices=["latest", "best"], default="latest")
    ap.add_argument("--no-base", action="store_true", help="skip the base-alone row of each SAC run")
    ap.add_argument("--no-tuned", action="store_true", help="classical controllers with default knobs")
    ap.add_argument("--max-inflight", type=int, default=1)
    ap.add_argument("--guard-source", choices=["controller", "auto", "ack"], default=None,
                    help="env route: where the in-flight guard counts unacknowledged commands (default: env/run config)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1, help="torch threads per worker")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=str(REPO / "reports" / "results"))
    args = ap.parse_args(argv)
    if args.seed < 100_000:
        raise SystemExit("evaluation seeds must be >= 100000 (plans/06)")
    clock = None if args.command_clock == "packet" else float(args.command_clock)
    cells = parse_cells(args.cells)
    specs = parse_methods(args.methods, with_base=not args.no_base, ckpt=args.ckpt)
    tag = args.tag or datetime.now(UTC).strftime("eval_%Y%m%d_%H%M")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_jobs = len(specs) * len(args.profiles) * len(cells)
    print(f"{len(specs)} methods ({', '.join(s.label for s in specs)}) x {len(args.profiles)} profiles x {len(cells)} "
          f"cells = {n_jobs} jobs, {args.paths} paths/cell, clock {clock}, workers {args.workers}", flush=True)
    t0 = time.perf_counter()
    done = 0

    def progress(r: CellResult) -> None:
        nonlocal done
        done += 1
        print(f"[{done:3d}/{n_jobs}] {r.profile:8s} ({r.speed:3d},{r.size:5.1f}) {r.name:28s} mean {r.mean:6.2f} "
              f"p95 {r.p95:6.2f} pass {100 * r.pass_rate:5.1f} % [{100 * r.ci_lo:.0f}, {100 * r.ci_hi:.0f}] "
              f"({r.n_paths} paths, {r.seconds:.0f} s)", flush=True)

    results = run_grid(specs, args.profiles, cells, n_paths=args.paths, seed=args.seed, command_clock_ms=clock,
                       workers=args.workers, progress=progress, tuned=not args.no_tuned,
                       max_inflight=args.max_inflight, threads=args.threads, guard_source=args.guard_source)
    secs = time.perf_counter() - t0
    env_guard = ("one command per clock slot unless ChaseEnv's client-side in-flight guard (AckGuard, max_inflight "
                 f"{args.max_inflight}, min_send 5 ms; the controller's own in-flight count when it has one) "
                 "withholds it — `skip` = withheld slots" if clock is not None else "one command per packet, no guard")
    meta = {"tag": tag, "methods": args.methods, "env_guard": env_guard, "specs": [s.to_dict() for s in specs],
            "profiles": args.profiles,
            "cells": cells, "paths": args.paths, "seed": args.seed, "command_clock_ms": clock, "ckpt": args.ckpt,
            "baseline": args.baseline, "workers": args.workers, "seconds": secs,
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds")}
    json_path = save_results(out_dir / f"{tag}.json", results, meta)
    md_path = out_dir / f"{tag}.md"
    write_report(md_path, results, meta, args.baseline, args.n_boot)
    for p in args.profiles:
        print(headline_table(results, p))
    if args.baseline:
        print(paired_table(results, args.baseline, n_boot=args.n_boot))
    print(f"wrote {md_path} and {json_path} ({secs:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
