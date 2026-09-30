"""Average repeated sweeps over seeds (scripts/run_campaign8.ps1: 5 seeds x {informed, blind}).

    uv run python scripts/seed_summary.py --group informed=rep_inf_s21,rep_inf_s22,... \
        --group blind=rep_blind_s21,... --tex reports/latex/seeds_table.tex --cells-tex reports/latex/seeds_cells.tex \
        --fig reports/latex/figs/seeds.png --json reports/seeds.json

Per run and coarse cell (first non-anchor visit, eval phase): error % over all packets and over reachable packets
(excluding those within 0.3 s of a target outside the command box, the app's bottom edge). Per group:
* per-seed summary numbers (mean over the 25 cells, mean without 500/10, mean at speeds 100-400, cells <= 1 %), then
  their mean, standard deviation and 95 % confidence interval over seeds (Student t);
* per cell: mean and standard deviation over seeds.
Three views: all packets; reachable packets; "clean" = reachable packets in cells where the app did not stall (a cell
is stalled when any 30 s metrics row in it has fewer than 50 % of the commands applied: the app stopped taking
commands, as in the repeat campaign's seed-22 runs, 30 Sep 15:33-15:47 and 17:05-17:23 IST). Stalled cells are left
out of the clean means, which are then over fewer cells.
With two groups of equal seeds (same seed = same cell order), the paired difference per seed.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

SPEEDS, SIZES = (100, 200, 300, 400, 500), (10, 30, 50, 70, 100)
T975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}


def stalled_cells(d: Path, cfg: dict, clk: dict, min_applied: float = 50.0) -> set[int]:
    """Cell indices with a metrics row (>= 50 packets) whose applied-command share is below min_applied."""
    ph = cfg["sweep"]["phases_s"]
    cs = sum(ph.values())
    w0 = datetime.fromisoformat(clk["wall"])
    out = set()
    with open(d / "metrics.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["packets"]) >= 50]
    for r in rows:
        t = (datetime.fromisoformat(r["wall"]) - w0).total_seconds() + clk["sched_s"]
        if float(r["applied_pct"]) < min_applied:
            for c in cfg["sweep"]["cells"]:
                if c["t0"] <= t < c["t0"] + cs:
                    out.add(c["i"])
    return out


def run_cells(run: str, data: Path) -> dict[str, tuple[float, float, float]]:
    d = data / run
    cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    with open(d / "events.jsonl", encoding="utf-8") as f:
        clk = next(e for e in (json.loads(line) for line in f) if e["kind"] == "clock")
    stalled = stalled_cells(d, cfg, clk)
    ds = [x for x in sorted(glob.glob(str(d / "log" / "2*"))) if Path(x, "packets.parquet").exists()]
    p = {k: np.concatenate([np.asarray(pq.read_table(Path(x, "packets.parquet")).column(k)) for x in ds])
         for k in ("t_arrival_us", "gx", "gy", "ex", "ey")}
    ts = (p["t_arrival_us"] - clk["perf_us"]) / 1e6 + clk["sched_s"]
    ph, hi = cfg["sweep"]["phases_s"], cfg["trust"]["hi_init"]
    miss = p["ex"].astype(bool) | p["ey"].astype(bool)
    out: dict[str, tuple[float, float, float]] = {}
    for c in sorted(cfg["sweep"]["cells"], key=lambda c: (c.get("anchor", False), c["i"])):
        key = f"{c['speed']}/{int(c['size'])}"
        if key in out and not np.isnan(out[key][2]):
            continue
        t0 = c["t0"] + ph["settle"] + ph["train"]
        m = (ts >= t0) & (ts < t0 + ph["eval"])
        if m.sum() < 100:
            continue
        off = round(0.56 * c["size"]) - 20
        outb = (p["gx"] + off > hi[0] - 2) | (p["gy"] + off > hi[1] - 2) | (p["gx"] + off < 2) | (p["gy"] + off < 2)
        near = np.convolve(outb.astype(float), np.ones(20), "same") > 0
        reach = 100 * float(miss[m & ~near].mean())
        if key in out:  # a stalled first visit: a clean anchor repeat can stand in for the clean view only
            if c["i"] not in stalled:
                out[key] = (out[key][0], out[key][1], reach)
            continue
        out[key] = (100 * float(miss[m].mean()), reach, float("nan") if c["i"] in stalled else reach)
    return out


def summary(cells: dict[str, tuple[float, float, float]], j: int) -> dict[str, float]:
    keys = [f"{s}/{z}" for s in SPEEDS for z in SIZES if f"{s}/{z}" in cells and not np.isnan(cells[f"{s}/{z}"][j])]
    v = np.array([cells[k][j] for k in keys])
    no510 = np.array([cells[k][j] for k in keys if k != "500/10"])
    low = np.array([cells[k][j] for k in keys if not k.startswith("500/")])
    s500 = np.array([cells[k][j] for k in keys if k.startswith("500/") and k != "500/10"])
    return {"mean25": float(v.mean()), "mean_no510": float(no510.mean()), "speeds100_400": float(low.mean()),
            "speed500_30_100": float(s500.mean()), "le1": float((v <= 1).sum()), "n_cells": float(len(v))}


def ci(x: list[float]) -> tuple[float, float, float]:
    a = np.asarray(x, float)
    if len(a) < 2:
        return float(a.mean()), float("nan"), float("nan")
    sd = float(a.std(ddof=1))
    return float(a.mean()), sd, T975.get(len(a) - 1, 1.96) * sd / np.sqrt(len(a))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", action="append", required=True, help="name=run1,run2,...")
    ap.add_argument("--data", default="data/online")
    ap.add_argument("--tex", default=None)
    ap.add_argument("--cells-tex", default=None)
    ap.add_argument("--fig", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    groups: dict[str, dict[str, dict]] = {}
    for g in a.group:
        name, runs = g.split("=", 1)
        groups[name] = {r: run_cells(r, Path(a.data)) for r in runs.split(",") if (Path(a.data) / r).exists()}
    metrics = ("mean25", "mean_no510", "speeds100_400", "speed500_30_100", "le1")
    res: dict = {}
    for name, runs in groups.items():
        res[name] = {"runs": list(runs), "all": {}, "reach": {}, "cells": {}}
        for j, lab in ((0, "all"), (1, "reach"), (2, "clean")):
            per = [summary(c, j) for c in runs.values()]
            res[name][lab] = {m: ci([p[m] for p in per]) for m in metrics}
            res[name][lab]["per_seed"] = per
        for k in [f"{s}/{z}" for s in SPEEDS for z in SIZES]:
            vals = [c[k] for c in runs.values() if k in c]
            if vals:
                v = np.array(vals)
                cl = v[~np.isnan(v[:, 2]), 2]
                res[name]["cells"][k] = {"all": ci(list(v[:, 0])), "reach": ci(list(v[:, 1])),
                                         "clean": ci(list(cl)) if len(cl) else (np.nan, np.nan, np.nan),
                                         "n": len(v), "n_clean": len(cl)}
        res[name]["stalled"] = {r: sorted(k for k, v in c.items() if np.isnan(v[2])) for r, c in runs.items()}
        print(f"== {name}: {len(runs)} runs ({', '.join(runs)})")
        print("  stalled cells:", {r: v for r, v in res[name]["stalled"].items() if v})
        for lab in ("all", "reach", "clean"):
            print(f"  {lab:5s} " + "  ".join(f"{m} {res[name][lab][m][0]:.2f}±{res[name][lab][m][1]:.2f} "
                                              f"(CI ±{res[name][lab][m][2]:.2f})" for m in metrics))
    names = list(groups)
    paired = None
    if len(names) == 2:
        g1, g2 = (groups[n] for n in names)
        seeds = lambda runs: {r.rsplit("_s", 1)[-1]: r for r in runs}
        s1, s2 = seeds(g1), seeds(g2)
        common = sorted(set(s1) & set(s2))
        if common:
            paired = {}
            for j, lab in ((0, "all"), (1, "reach"), (2, "clean")):
                d = [summary(g2[s2[s]], j)["mean_no510"] - summary(g1[s1[s]], j)["mean_no510"] for s in common]
                paired[lab] = ci(d)
            print(f"  paired {names[1]} - {names[0]} (mean without 500/10), seeds {common}: "
                  + "  ".join(f"{lab} {paired[lab][0]:+.2f}±{paired[lab][1]:.2f} (CI ±{paired[lab][2]:.2f})"
                              for lab in paired))
            res["paired"] = {"seeds": common, **paired}
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1), encoding="utf-8")
    labels = {"mean25": "mean, 25 cells", "mean_no510": "mean without 500/10", "speeds100_400": "speeds 100--400",
              "speed500_30_100": "speed 500, sizes 30--100", "le1": r"cells $\le$1\,\%"}
    if a.tex:
        L = [r"\begin{table}[H]\centering\small",
             (r"\caption{Repeated sweeps: summary numbers per seed, then their mean $\pm$ standard deviation over seeds "
              r"and the 95\,\% confidence half-width (Student $t$). Eval error \% of the deterministic policy, 120\,s "
              r"eval windows; ``reachable'' excludes packets near a target outside the command box; ``clean'' also "
              r"leaves out cells where the app stalled (fewer than half the commands applied).}"),
             r"\label{tab:seeds}",
             r"\begin{tabular}{ll" + "r" * len(names) + r"}\toprule",
             " & & " + " & ".join(f"{n} (n={len(groups[n])})" for n in names) + r"\\\midrule"]
        heads = {"all": "all packets", "reach": "reachable", "clean": "clean"}
        for lab in ("all", "reach", "clean"):
            for m in metrics:
                cellv = []
                for n in names:
                    mu, sd, h = res[n][lab][m]
                    fmt = "{:.1f}" if m == "le1" else "{:.2f}"
                    cellv.append(fmt.format(mu) + r" $\pm$ " + fmt.format(sd) + r" \scriptsize{[$\pm$" + fmt.format(h) + "]}")
                L.append((heads[lab] if m == metrics[0] else "") + f" & {labels[m]} & " + " & ".join(cellv) + r"\\")
            if lab != "clean":
                L.append(r"\midrule")
        if paired:
            L.append(r"\midrule")
            for lab in ("all", "reach", "clean"):
                mu, sd, h = paired[lab]
                L.append(rf"paired & {names[1]} $-$ {names[0]}, {heads[lab]} (w/o 500/10) & "
                         rf"\multicolumn{{{len(names)}}}{{c}}{{{mu:+.2f} $\pm$ {sd:.2f} [$\pm${h:.2f}]}}\\")
        L.append(r"\bottomrule\end{tabular}\end{table}")
        Path(a.tex).write_text("\n".join(L) + "\n", encoding="utf-8")
    if a.cells_tex:
        L = [r"\begin{table}[H]\centering\scriptsize",
             (r"\caption{Repeated sweeps per cell: clean eval error \% (reachable packets, stalled cells left out), mean "
              r"$\pm$ standard deviation over seeds; the number of seeds in brackets when a stall removed one.}"),
             r"\label{tab:seedcells}",
             r"\begin{tabular}{l" + "r" * len(names) + r"}\toprule",
             "cell & " + " & ".join(names) + r"\\\midrule"]
        for k in [f"{s}/{z}" for s in SPEEDS for z in SIZES]:
            row = []
            for n in names:
                c = res[n]["cells"].get(k)
                if c is None or not c["n_clean"]:
                    row.append("--")
                else:
                    sd = "" if np.isnan(c["clean"][1]) else f" $\\pm$ {c['clean'][1]:.2f}"
                    row.append(f"{c['clean'][0]:.2f}{sd}" + (f" ({c['n_clean']})" if c["n_clean"] < c["n"] else ""))
            L.append(f"{k} & " + " & ".join(row) + r"\\")
        L.append(r"\bottomrule\end{tabular}\end{table}")
        Path(a.cells_tex).write_text("\n".join(L) + "\n", encoding="utf-8")
    if a.fig:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, len(SPEEDS), figsize=(14, 3.3), sharey=True)
        for j, sp in enumerate(SPEEDS):
            for k, n in enumerate(names):
                mu = [res[n]["cells"].get(f"{sp}/{z}", {"clean": (np.nan, np.nan, np.nan)})["clean"][0] for z in SIZES]
                sd = [res[n]["cells"].get(f"{sp}/{z}", {"clean": (np.nan, np.nan, np.nan)})["clean"][1] for z in SIZES]
                x = np.array(SIZES) + (k - (len(names) - 1) / 2) * 2.5
                axs[j].errorbar(x, np.maximum(mu, 0.01), yerr=np.nan_to_num(sd), fmt="o-", capsize=2, label=n, ms=3)
            axs[j].set_yscale("log")
            axs[j].axhline(1.0, color="0.6", lw=0.8, ls="--")
            axs[j].set_title(f"speed {sp}", fontsize=9)
            axs[j].set_xlabel("size %")
        axs[0].set_ylabel("eval error % (clean, log)")
        axs[-1].legend(fontsize=7)
        fig.suptitle("Repeated sweeps: mean ± sd over seeds", fontsize=10)
        fig.tight_layout()
        fig.savefig(a.fig, dpi=130)


if __name__ == "__main__":
    main()
