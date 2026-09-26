"""Blind-window / active-sensing study (reports/active_sensing.md).

    nice -n 10 python scripts/study_active_sensing.py run      # twin runs  -> runs/active_sensing/*.pkl
    nice -n 10 python scripts/study_active_sensing.py analyze  # bound, tables, figures -> reports/

Cells (speed, size) = (100, 10) and (200, 50), profile nominal, 5.5 ms command clock, 241 paths (240 junctions;
path 0, the cold start, is excluded from every statistic).  Eval seeds 100000 / 100001; the knobs (window 40,
kappa 1, lambda 0.05, gamma 1) were chosen on dev seed 5000 (41 paths per cell).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "runs" / "active_sensing"
FIG = REPO / "reports" / "figures"
OUT_JSON = REPO / "reports" / "results" / "active_sensing.json"
CELLS = {(100, 10.0): 100_000, (200, 50.0): 100_001}
W_MAIN = 40
KNOBS = {"kappa": 1.0, "lam": 0.05, "gamma": 1.0}
EXAMPLE_PIDS = tuple(range(3, 13))


def jobs(n_paths: int) -> list[dict]:
    out = []
    for (sp, sz), seed in CELLS.items():
        names = [("lead", {}), ("hold", {}), ("passive", {}), ("greedy", {}), ("infogain", {}), ("voi", {}),
                 ("oracle", {})]
        if sp == 100:
            names += [("passive", {"window": 20}), ("greedy", {"window": 20})]
        for pol, extra in names:
            kw = {"policy": pol, "speed": sp, "size": sz, "seed": seed, "n_paths": n_paths, "window": W_MAIN,
                  "kappa": KNOBS["kappa"], "lam": KNOBS["lam"], "gamma": KNOBS["gamma"]}
            kw.update(extra)
            if pol == "greedy" and sp == 100 and "window" not in extra:
                kw["record_pids"] = EXAMPLE_PIDS
            kw["tag"] = f"s{sp}z{int(sz)}_{pol}_W{kw['window']}"
            out.append(kw)
    return out


def _run(kw: dict) -> str:
    from chase.analysis.study import run_study

    kw = dict(kw)
    tag = kw.pop("tag")
    path = RAW / f"{tag}.pkl"
    if path.exists():
        return f"{tag}: cached"
    t0 = time.time()
    r = run_study(**kw)
    with open(path, "wb") as f:
        pickle.dump(r, f)
    return f"{tag}: mean {np.mean(r.errors[1:]):.2f} % in {time.time() - t0:.0f} s"


def cmd_run(args) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    js = jobs(args.paths)
    # longest first (N = 200 paths are twice as long)
    js.sort(key=lambda k: (-k["speed"], k["policy"] == "lead"))
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as ex:
        for msg in ex.map(_run, js):
            print(msg, flush=True)


# ============================================================================================ analysis
def _load(tag: str):
    with open(RAW / f"{tag}.pkl", "rb") as f:
        return pickle.load(f)


def _pct(d: np.ndarray, q) -> list[float]:
    d = d[np.isfinite(d)]
    return [float(v) for v in np.percentile(d, q)] if d.size else [float("nan")] * len(q)


def cmd_analyze(args) -> None:
    from chase.analysis.blind_window import (
        bootstrap_mean_ci,
        first_snapshot,
        info_bound,
        junction_matrix,
        relock_tick,
        window_stats,
    )
    from chase.analysis.study import get_table

    FIG.mkdir(parents=True, exist_ok=True)
    out: dict = {"meta": {"cells": [list(c) for c in CELLS], "seeds": list(CELLS.values()), "window": W_MAIN,
                          "knobs": KNOBS, "profile": "nominal", "command_clock_ms": 5.5}, "cells": {}}
    curves: dict = {}
    spreads: dict = {}
    for sp, sz in CELLS:
        key = f"({sp},{int(sz)})"
        pols = ["lead", "hold", "passive", "greedy", "infogain", "voi", "oracle"]
        runs = {p: _load(f"s{sp}z{int(sz)}_{p}_W{W_MAIN}") for p in pols}
        if sp == 100:
            for p in ("passive", "greedy"):
                runs[f"{p}_W20"] = _load(f"s{sp}z{int(sz)}_{p}_W20")
        lead = runs["lead"]
        cell: dict = {"n_ticks_per_path": float(np.mean(lead.path_ticks[1:])), "two_t": lead.two_t, "lim": lead.lim}
        # ---- anatomy (lead)
        pids, M = junction_matrix(lead)
        fs = first_snapshot(lead)
        rl = np.array([relock_tick(row[10:]) for row in M])
        ws20 = window_stats(lead, 20)
        ws40 = window_stats(lead, 40)
        cell["anatomy"] = {
            "n_junctions": len(pids),
            "first_snapshot_ms_p5_50_95": _pct(fs["snap_ms"], [5, 50, 95]),
            "first_snapshot_tick_shown_p5_50_95": _pct(fs["snap_k"], [5, 50, 95]),
            "first_flag_ms_p5_50_95": _pct(fs["flag_ms"], [5, 50, 95]),
            "lead_relock_tick_p25_50_75_90": _pct(rl, [25, 50, 75, 90]),
            "lead_relock_never_frac": float(np.mean(~np.isfinite(rl))),
            "lead_pre10_misses": ws20["pre_per_junction"],
            "lead_post20_misses": ws20["post_W_per_junction"], "lead_post40_misses": ws40["post_W_per_junction"],
            "lead_share_post20": ws20["share_post_W"], "lead_share_post40": ws40["share_post_W"],
            "lead_err_pct": ws40["err_pct"], "lead_err_pct_post40": ws40["err_pct_post_W"],
            "lead_err_pct_excl_post40": ws40["err_pct_excl_post_W"],
        }
        # ---- information-limited bound (offline, per tick Bayes decisions)
        t0 = time.time()
        b = info_bound(lead, get_table(sp), S=4096, Kb=W_MAIN)
        bound = {}
        for v in ("prior", "snap", "fresh"):
            per_j = b[v]["miss"].sum(axis=1).astype(float)
            m, lo, hi = bootstrap_mean_ci(per_j)
            bound[v] = {"misses_per_junction": m, "ci": [lo, hi],
                        "expected_misses_per_junction": float((1 - b[v]["p_in"]).sum(axis=1).mean()),
                        "err_pct_equiv": float(100 * m / cell["n_ticks_per_path"]),
                        "curve": b[v]["miss"].mean(axis=0).tolist()}
        bound["seconds"] = time.time() - t0
        cell["bound"] = bound
        # ---- policies: full-path Error %, window misses, per-command cost
        pol_rows = {}
        base_err = np.asarray(lead.errors[1:], float)
        for name, r in runs.items():
            e = np.asarray(r.errors[1:], float)
            ws = window_stats(r, W_MAIN)
            post = ws["post"]
            m, lo, hi = bootstrap_mean_ci(e)
            dm, dlo, dhi = bootstrap_mean_ci(e, paired_with=base_err)
            jm, jlo, jhi = bootstrap_mean_ci(post)
            _p, Mr = junction_matrix(r)
            dec = r.decisions
            row = {"err_mean": m, "err_ci": [lo, hi], "delta_vs_lead": dm, "delta_ci": [dlo, dhi],
                   "pass_rate": float(np.mean(e < 1.0)),
                   "win_misses_per_junction": jm, "win_ci": [jlo, jhi],
                   "err_pct_excl_window": ws["err_pct_excl_post_W"], "curve": np.nanmean(Mr, axis=0).tolist(),
                   "n_paths": int(e.size), "seconds": r.seconds}
            if dec.size and np.isfinite(dec[:, 11]).any():
                row["cmd_ms_p50_90_99"] = _pct(dec[:, 11], [50, 90, 99])
                row["obs_ms_p50_99"] = _pct(np.asarray(r.obs_ms), [50, 99]) if r.obs_ms else None
                row["bank_ms_median"] = float(np.median(r.bank_ms)) if r.bank_ms else None
                row["lead_cmd_ms_median"] = r.base_ms_median
            pol_rows[name] = row
            if name in ("passive", "greedy", "voi") and dec.size:
                k = dec[:, 1].astype(int)
                sd = dec[:, 7]
                spreads.setdefault(key, {})[name] = [float(np.nanmedian(sd[k == kk])) if np.any(k == kk)
                                                     else float("nan") for kk in range(W_MAIN)]
                spreads[key][name + "_p_in"] = [float(np.nanmean(dec[k == kk, 5])) if np.any(k == kk)
                                                else float("nan") for kk in range(W_MAIN)]
        # paired: flags vs no flags (the core question)
        for a, bname in (("greedy", "passive"), ("voi", "greedy"), ("infogain", "greedy"), ("voi", "passive")):
            ra, rb = runs[a], runs[bname]
            pa, pb = window_stats(ra, W_MAIN)["post"], window_stats(rb, W_MAIN)["post"]
            dm, dlo, dhi = bootstrap_mean_ci(pa, paired_with=pb)
            em, elo, ehi = bootstrap_mean_ci(np.asarray(ra.errors[1:]), paired_with=np.asarray(rb.errors[1:]))
            pol_rows[f"{a}-{bname}"] = {"win_misses_delta": dm, "ci": [dlo, dhi], "err_delta": em,
                                        "err_ci": [elo, ehi]}
        cell["policies"] = pol_rows
        cell["worked_example"] = _pick_example(runs["greedy"]) if sp == 100 else None
        out["cells"][key] = cell
        curves[key] = (pol_rows, bound)
        if sp == 100:
            _fig_example(runs["greedy"], cell["worked_example"])
        print(key, "done", flush=True)
    _fig_curves(curves)
    _fig_spread(spreads, out)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)
    _print_summary(out)


def _pick_example(r) -> int | None:
    """A recorded junction where the flags visibly steer the target before the first snapshot."""
    best, best_score = None, -1.0
    for pid, tr in r.traces.items():
        pre = [d for d in tr if d["n_snap"] == 0 and d["n_flag"] > 0]
        if len(pre) < 4:
            continue
        sc = max(d["n_flag"] for d in pre) * (1.0 - min(d["p_in"] for d in pre))
        if sc > best_score:
            best, best_score = pid, sc
    return None if best is None else int(best)


# ============================================================================================ figures
def _style():
    from chase.eval.plots import COLORS, _legend, _style

    return COLORS, _style, _legend


LABEL = {"lead": "lead", "hold": "hold at p0", "passive": "passive (snapshots)", "greedy": "greedy (+ flags)",
         "voi": "VOI lookahead (+ flags)", "infogain": "info-gain λ (+ flags)", "oracle": "window oracle"}


def _fig_curves(curves: dict) -> None:
    import matplotlib.pyplot as plt

    COLORS, style, _legend = _style()
    col = {"lead": COLORS["blue"], "passive": COLORS["orange"], "greedy": COLORS["aqua"], "voi": COLORS["violet"],
           "hold": COLORS["muted"]}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, facecolor=COLORS["surface"])
    r = np.arange(-10, 40)
    for ax, (key, (rows, bound)) in zip(axes, curves.items()):
        style(ax)
        for p in ("lead", "hold", "passive", "greedy", "voi"):
            ax.plot(r, rows[p]["curve"], color=col[p], lw=2 if p != "hold" else 1.2, label=LABEL[p],
                    ls="-" if p != "hold" else ":")
        kb = np.arange(len(bound["snap"]["curve"]))
        ax.plot(kb, bound["snap"]["curve"], color=COLORS["ink"], lw=1.2, ls="--", label="snapshot-only bound")
        ax.axvline(0, color=COLORS["axis"], lw=1)
        ax.set_title(f"(speed, size) = {key}", fontsize=10)
        ax.set_xlabel("ticks since junction (first tick of the new path = 0)")
        ax.set_xlim(-10, 39)
    axes[0].set_ylabel("P(tick flagged)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, fontsize=8, labelcolor=COLORS["ink2"])
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "as_error_vs_tick.png", dpi=150, facecolor=COLORS["surface"])
    plt.close(fig)


def _fig_spread(spreads: dict, out: dict) -> None:
    import matplotlib.pyplot as plt

    COLORS, style, legend = _style()
    col = {"passive": COLORS["orange"], "greedy": COLORS["aqua"], "voi": COLORS["violet"]}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), facecolor=COLORS["surface"])
    for ax, (key, d) in zip(axes, spreads.items()):
        style(ax)
        for p in ("passive", "greedy", "voi"):
            if p in d:
                ax.plot(np.arange(len(d[p])), d[p], color=col[p], lw=2, label=LABEL[p])
        lim = out["cells"][key]["lim"]
        ax.axhline(lim, color=COLORS["muted"], lw=1, ls=":", label="box half-width (px)")
        ax.set_yscale("log")
        from matplotlib.ticker import FormatStrFormatter, NullFormatter

        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks([3, 5, 10, 20, 40, 60])
        ax.set_title(f"posterior spread of the green at the scored tick, {key}", fontsize=10)
        ax.set_xlabel("tick of the new path")
    axes[0].set_ylabel("median posterior sd (px, log)")
    legend(axes[0], loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "as_posterior_spread.png", dpi=150, facecolor=COLORS["surface"])
    plt.close(fig)


def _fig_example(r, pid) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if pid is None:
        return
    COLORS, style, _legend = _style()
    tr = r.traces[pid]
    t = r.ticks[r.ticks["pid"] == pid]
    g = np.stack([t["gx"], t["gy"]], axis=1)
    p0 = np.asarray(r.path_info[pid]["p0"])
    snap_first = next((d["k"] for d in tr if d["n_snap"] > 0), None)
    want = [0, 3, 6, 9] + ([snap_first] if snap_first is not None and snap_first > 9 else [])
    if snap_first is not None and snap_first <= 9:
        want = [0, 3, max(4, snap_first - 1), snap_first, snap_first + 3]
    sel = [next(d for d in tr if d["k"] >= k) for k in want if any(d["k"] >= k for d in tr)]
    fig, axes = plt.subplots(1, len(sel), figsize=(3.2 * len(sel), 3.4), facecolor=COLORS["surface"])
    lim = r.lim
    for ax, d in zip(np.atleast_1d(axes), sel):
        style(ax)
        k = d["k"]
        pts = np.asarray(d["pts"])
        ax.scatter(pts[:, 0], pts[:, 1], s=8, color=COLORS["blue"], alpha=0.25, lw=0,
                   label="posterior sample at tick k")
        ax.plot(g[:k + 12, 0], g[:k + 12, 1], color=COLORS["ink2"], lw=1, label="true green (ticks 0..k+11)")
        ax.plot(g[k, 0], g[k, 1], "o", color=COLORS["red"], ms=7, label="true green at k")
        ax.plot(p0[0], p0[1], "s", color=COLORS["ink"], ms=5, label="p0")
        c = d["c"]
        ax.add_patch(Rectangle((c[0] - lim, c[1] - lim), 2 * lim, 2 * lim, fill=False, ec=COLORS["aqua"], lw=2))
        fl = r.ticks[(r.ticks["pid"] == pid) & (r.ticks["k"] < k)]["flag"]
        ax.set_title(f"k = {k}: {d['n_flag']} flag pairs, {d['n_snap']} snapshots\n"
                     f"P(in) = {d['p_in']:.2f}, flagged so far {int(fl.sum())}", fontsize=8)
        ax.set_aspect("equal")
        kmax = max(dd["k"] for dd in sel)
        box = np.vstack([p0, g[:kmax + 1]])
        cen = 0.5 * (box.min(axis=0) + box.max(axis=0))
        span = max(130.0, 0.5 * float((box.max(axis=0) - box.min(axis=0)).max()) + lim + 20)
        ax.set_xlim(cen[0] - span, cen[0] + span)
        ax.set_ylim(cen[1] + span, cen[1] - span)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=6, loc="lower left")
    fig.suptitle(f"Worked junction (100,10), greedy flag filter, path {pid} (y down, pane px; box = ±{lim} px "
                 f"acceptance on the green)", fontsize=9, color=COLORS["ink"])
    fig.tight_layout()
    fig.savefig(FIG / "as_worked_junction.png", dpi=150, facecolor=COLORS["surface"])
    plt.close(fig)


def _print_summary(out: dict) -> None:
    for key, c in out["cells"].items():
        print(f"== {key}  lead anatomy:", json.dumps(c["anatomy"]))
        for v, b in c["bound"].items():
            if isinstance(b, dict):
                print(f"   bound {v}: {b['misses_per_junction']:.2f} [{b['ci'][0]:.2f},{b['ci'][1]:.2f}] "
                      f"exp {b['expected_misses_per_junction']:.2f} = {b['err_pct_equiv']:.2f} %")
        for p, row in c["policies"].items():
            if "err_mean" in row:
                print(f"   {p:12s} err {row['err_mean']:.2f} [{row['err_ci'][0]:.2f},{row['err_ci'][1]:.2f}] "
                      f"Δlead {row['delta_vs_lead']:+.2f} [{row['delta_ci'][0]:+.2f},{row['delta_ci'][1]:+.2f}] "
                      f"win {row['win_misses_per_junction']:.2f} [{row['win_ci'][0]:.2f},{row['win_ci'][1]:.2f}] "
                      f"excl {row['err_pct_excl_window']:.2f} pass {row['pass_rate']:.2f} "
                      f"cmd {row.get('cmd_ms_p50_90_99')} obs {row.get('obs_ms_p50_99')} "
                      f"bank {row.get('bank_ms_median')} lead {row.get('lead_cmd_ms_median')}")
            else:
                print(f"   {p:18s} Δwin {row['win_misses_delta']:+.2f} [{row['ci'][0]:+.2f},{row['ci'][1]:+.2f}] "
                      f"Δerr {row['err_delta']:+.3f} [{row['err_ci'][0]:+.3f},{row['err_ci'][1]:+.3f}]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--paths", type=int, default=241)
    r.add_argument("--workers", type=int, default=2)
    sub.add_parser("analyze")
    args = ap.parse_args()
    {"run": cmd_run, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
