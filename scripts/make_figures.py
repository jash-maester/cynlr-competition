"""Report figures (EV-2) -> ``reports/figures/`` (matplotlib Agg).

    # (a) N x size heatmaps of mean Error % per method per profile from an evaluate.py result file
    uv run python scripts/make_figures.py --results reports/results/full.json
    # (b) trajectory overlay, (c) error-vs-time around a junction, (d) d-hat vs true delay, for one path
    uv run python scripts/make_figures.py --trace env:lead sac:runs/<id> --profile nominal --cell 200,50 --path 1
    # (e) training curves from runs/<id>/eval.csv with the base as a horizontal line
    uv run python scripts/make_figures.py --runs runs/<id1> runs/<id2>

Traces run inside ``ChaseEnv`` (B = 1, cell seed ``--seed``), so a classical controller is traced as
``env:<name>``; the first ``--trace`` method gives (b) and (d), every ``--trace`` method is a series in (c).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from chase.eval import plots
from chase.eval.harness import group_of, load_results, parse_methods, run_env_cell

MS = 1000.0


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / name
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    print(f"wrote {p}")
    return p


# ------------------------------------------------------------------------------------------ (a)
def heatmaps_from_results(path: Path, out: Path, prefix: str) -> Path:
    meta, results = load_results(path)
    profiles = list(dict.fromkeys(r.profile for r in results))
    speeds = sorted({r.speed for r in results})
    sizes = sorted({r.size for r in results})
    groups = list(dict.fromkeys(group_of(r) for r in results))
    table: dict[tuple[str, str], np.ndarray] = {}
    for p in profiles:
        for g in groups:
            v = np.full((len(speeds), len(sizes)), np.nan)
            for r in results:
                if r.profile == p and group_of(r) == g:
                    i, j = speeds.index(r.speed), sizes.index(r.size)
                    v[i, j] = r.mean if np.isnan(v[i, j]) else np.nanmean([v[i, j], r.mean])  # seeds: mean
            table[(p, g)] = v
    tag = meta.get("tag", path.stem)
    fig = plots.heatmap_grid(table, profiles, groups, speeds, sizes, title=f"mean Error % per cell · {tag}")
    return _save(fig, out, f"{prefix}heatmap_{tag}.png")


# ------------------------------------------------------------------------------------------ (b)-(d)
def trace_figures(methods: list[str], profile: str, cell: tuple[int, float], seed: int, n_paths: int,
                  path_index: int, out: Path, prefix: str, window_ms: tuple[float, float] = (-250.0, 450.0),
                  ckpt: str = "latest") -> list[Path]:
    specs = parse_methods(methods, with_base=False, ckpt=ckpt)
    if any(s.kind == "grid" for s in specs):
        raise SystemExit("traces run inside ChaseEnv: write classical controllers as env:<name>")
    traces = []
    for s in specs:
        _res, tr = run_env_cell(s, profile, cell[0], cell[1], n_paths=n_paths, seed=seed, trace=True)
        traces.append((s.label, tr))
        print(f"traced {s.label}: {tr['ticks'].size} ticks, {tr['steps'].size} commands, mean Error % {_res.mean:.2f}")
    written = []
    speed, size = cell
    cell_txt = f"{profile} · N={speed} · size {size:g} %"
    # (b) overlay of one path for the first method
    label, tr = traces[0]
    ticks, steps = tr["ticks"], tr["steps"]
    sel = ticks["path_id"] == path_index
    if not sel.any():
        raise SystemExit(f"path {path_index} not in the trace (paths 0..{int(ticks['path_id'].max())})")
    t0, t1 = int(ticks["t_us"][sel].min()), int(ticks["t_us"][sel].max())
    st = steps[(steps["t_send"] >= t0) & (steps["t_send"] <= t1)]
    fig = plots.trajectory_overlay(
        np.stack([ticks["gx"][sel], ticks["gy"][sel]], 1), np.stack([st["pkt_gx"], st["pkt_gy"]], 1),
        np.stack([st["cmd_x"], st["cmd_y"]], 1), flagged=ticks["flag"][sel], offset=tr["offset"],
        box_half=tr["two_t"], title=f"{label} · path {path_index} · {cell_txt}")
    written.append(_save(fig, out, f"{prefix}overlay_{_slug(label)}_p{path_index}.png"))
    # (c) error vs time around the junction at the start of that path, every traced method
    series, flags = {}, {}
    for label, tr in traces:
        tk = tr["ticks"]
        sel = tk["path_id"] == path_index
        if not sel.any():
            continue
        tj = float(tk["t_us"][sel].min()) / MS
        t = tk["t_us"] / MS - tj
        w = (t >= window_ms[0]) & (t <= window_ms[1])
        series[label] = (t[w], tr["err_tol"][w])
        flags[label] = tk["flag"][w]
    fig = plots.error_vs_time(series, flags, junctions_ms=[0.0], title=f"|error| / 2T around the junction into path "
                              f"{path_index} · {cell_txt}", xlim=window_ms, ylim=3.0)
    written.append(_save(fig, out, f"{prefix}error_vs_time_p{path_index}.png"))
    # (d) d-hat vs true delay for the first method over the traced span
    label, tr = traces[0]
    st, ap = tr["steps"], tr["applies"]
    tj = [float(tr["ticks"]["t_us"][tr["ticks"]["path_id"] == k].min()) / MS
          for k in np.unique(tr["ticks"]["path_id"]) if k > 0]
    fig = plots.delay_trace(st["t_send"] / MS, st["d_hat_ms"], ap["t_send"] / MS, ap["d_ms"], junctions_ms=tj,
                            title=f"{label} · delay estimate vs true send→apply delay · {cell_txt}")
    written.append(_save(fig, out, f"{prefix}delay_{_slug(label)}.png"))
    return written


def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_")


# ------------------------------------------------------------------------------------------ (e)
def training_figure(run_dirs: list[str], out: Path, prefix: str) -> Path:
    curves = {}
    base = []
    for rd in run_dirs:
        p = Path(rd)
        if not p.exists():
            p = REPO / rd
        with open(p / "eval.csv") as f:
            rows = list(csv.DictReader(f))
        steps = np.array([float(r["step"]) for r in rows])
        mean = np.array([float(r["eval_mean"]) for r in rows])
        curves[p.name] = (steps, mean)
        sp = p / "summary.json"
        if sp.exists():
            b = (json.loads(sp.read_text()).get("base_eval") or {}).get("base_mean")
            if b is not None:
                base.append(float(b))
    fig = plots.training_curves(curves, base_mean=float(np.mean(base)) if base else None,
                                title="eval mean Error % vs steps (deterministic policy, held-out seeds)")
    return _save(fig, out, f"{prefix}training_curves.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=None, help="evaluate.py json -> heatmaps")
    ap.add_argument("--trace", nargs="+", default=None, help="env-route methods to trace (env:lead, oracle, sac:...)")
    ap.add_argument("--profile", default="nominal")
    ap.add_argument("--cell", default="200,50")
    ap.add_argument("--seed", type=int, default=100_000)
    ap.add_argument("--paths", type=int, default=3, help="paths to simulate for the trace")
    ap.add_argument("--path", type=int, default=1, help="path index to draw (>= 1 so a junction precedes it)")
    ap.add_argument("--ckpt", choices=["latest", "best"], default="latest")
    ap.add_argument("--runs", nargs="+", default=None, help="run dirs -> training curves")
    ap.add_argument("--out", default=str(REPO / "reports" / "figures"))
    ap.add_argument("--prefix", default="")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if not (args.results or args.trace or args.runs):
        ap.error("nothing to do: give --results, --trace and/or --runs")
    if args.results:
        heatmaps_from_results(Path(args.results), out, args.prefix)
    if args.trace:
        s, z = args.cell.split(",")
        trace_figures(args.trace, args.profile, (int(s), float(z)), args.seed, max(args.paths, args.path + 1),
                      args.path, out, args.prefix, ckpt=args.ckpt)
    if args.runs:
        training_figure(args.runs, out, args.prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
