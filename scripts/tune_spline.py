"""Tune the spline / hedge controller knobs on the twin (seeds < 100000) and run the evaluation grid.

    uv run python scripts/tune_spline.py tune --controller hedge --profile nominal --cells 100,10 200,50 300,25 \\
        --trials 24 --n-paths 6 --seed 1234
    uv run python scripts/tune_spline.py grid --controllers spline hedge --profiles ideal nominal harsh \\
        --n-paths 8 --workers 6 --out reports/spline_grid.md

``tune`` is a random search over a handful of knobs (junction gate, polynomial window, hedge hand-over,
posterior kernel, delay bias) minimising the mean Error % over the cells; it prints the best knobs as a YAML
snippet for ``configs/classical_tuned.yaml`` (``{name: {profile: {knob: value}}}``).  ``grid`` runs the
evaluation cells on seeds ≥ 100000 (never used for tuning) with and without the 5.5 ms command clock and writes
the markdown table (``chase.classical.harness.markdown_table``).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chase.classical.harness import markdown_table, run_episode, run_grid

SPACE = {
    "gate_sigma": (3.0, 6.0),
    "window": (0.6, 1.3),
    "hedge_until": (2, 4),
    "cond_sigma_px": (2.0, 5.0),
    "idle_bias_ms": (0.5, 2.0),
    "extra_delay_ms": (-1.0, 1.0),
    "gate_speed": (2.0, 4.0),
}


def _sample(rng: np.random.Generator) -> dict:
    kw = {}
    for k, (lo, hi) in SPACE.items():
        if isinstance(lo, int):
            kw[k] = int(rng.integers(lo, hi + 1))
        else:
            kw[k] = float(np.round(rng.uniform(lo, hi), 3))
    return kw


def cmd_tune(a: argparse.Namespace) -> None:
    if a.seed >= 100_000:
        raise SystemExit("tuning seeds must be < 100000 (evaluation seeds are >= 100000)")
    cells = [tuple(int(v) for v in c.split(",")) for c in a.cells]
    rng = np.random.default_rng(a.seed)
    trials = [{}] + [_sample(rng) for _ in range(a.trials - 1)]  # trial 0 = the defaults
    results = []
    t0 = time.perf_counter()
    for i, kw in enumerate(trials):
        errs = []
        for j, (sp, sz) in enumerate(cells):
            r = run_episode(a.controller, a.profile, sp, sz, n_paths=a.n_paths, seed=a.seed + 17 * j,
                            command_clock_ms=a.clock, ctrl_kw=kw)
            errs.append(r.mean)
        score = float(np.mean(errs))
        results.append((score, kw, errs))
        print(f"trial {i:2d} mean {score:6.2f} %  cells {np.round(errs, 2).tolist()}  {kw}", flush=True)
    results.sort(key=lambda r: r[0])
    best = results[0]
    print(f"\nbest: mean {best[0]:.2f} % (defaults: {results[[r[1] for r in results].index({})][0]:.2f} %) "
          f"in {time.perf_counter() - t0:.0f} s")
    print("YAML for configs/classical_tuned.yaml:")
    print(f"{a.controller}:\n  {a.profile}:")
    for k, v in best[1].items():
        print(f"    {k}: {v}")


def cmd_grid(a: argparse.Namespace) -> None:
    cells = [(100, 10), (200, 50), (300, 25), (500, 10), (500, 100)]
    clocks = (None, 5.5) if a.clock == "both" else ((None,) if a.clock == "packet" else (5.5,))
    t0 = time.perf_counter()
    res = run_grid(a.controllers, a.profiles, cells, n_paths=a.n_paths, seed=a.seed, clocks=clocks,
                   workers=a.workers)
    table = markdown_table(res)
    print(table)
    print(f"total {time.perf_counter() - t0:.0f} s")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(table + "\n", encoding="utf-8")
        Path(a.out).with_suffix(".json").write_text(json.dumps([r.row() for r in res], indent=1), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune")
    t.add_argument("--controller", default="hedge")
    t.add_argument("--profile", default="nominal")
    t.add_argument("--cells", nargs="+", default=["100,10", "200,50", "300,25"])
    t.add_argument("--trials", type=int, default=16)
    t.add_argument("--n-paths", type=int, default=6)
    t.add_argument("--seed", type=int, default=1234)
    t.add_argument("--clock", type=float, default=None)
    t.set_defaults(fn=cmd_tune)
    g = sub.add_parser("grid")
    g.add_argument("--controllers", nargs="+", default=["spline", "hedge"])
    g.add_argument("--profiles", nargs="+", default=["ideal", "nominal", "harsh"])
    g.add_argument("--n-paths", type=int, default=8)
    g.add_argument("--seed", type=int, default=100_000)
    g.add_argument("--clock", choices=["both", "packet", "clock"], default="both")
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--out", default="reports/spline_grid.md")
    g.set_defaults(fn=cmd_grid)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
