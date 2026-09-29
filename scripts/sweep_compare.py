"""Compare sweeps cell by cell on the coarse grid (eval error %), from scripts/online_sweep_report.py JSON files.

    uv run python scripts/sweep_compare.py full=reports/sweep_full.json sched=reports/sweep_coarse_sched.json \
        --tex reports/latex/cmp_informed_table.tex --fig reports/latex/figs/cmp_informed.png --title "Informed"

Anchor repeats are dropped (first non-anchor visit of a cell, else its first visit). The full grid's coarse cells are
picked out, so the full informed sweep can serve as the reference for a coarse run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SPEEDS, SIZES = (100, 200, 300, 400, 500), (10, 30, 50, 70, 100)


def cells(path: str) -> dict[tuple[int, int], float]:
    out: dict[tuple[int, int], float] = {}
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = rows["cells"] if isinstance(rows, dict) else rows
    for c in sorted(rows, key=lambda c: (c.get("anchor", False), c["i"])):
        k = (int(c["speed"]), round(c["size"]))
        if k[0] in SPEEDS and k[1] in SIZES and k not in out and c.get("err_eval") is not None:
            out[k] = float(c["err_eval"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=path.json")
    ap.add_argument("--tex", default=None)
    ap.add_argument("--fig", default=None)
    ap.add_argument("--title", default="")
    ap.add_argument("--label", default=None, help="LaTeX label (default: tab:cmp + the title's letters)")
    a = ap.parse_args()
    names, data = [], []
    for s in a.runs:
        n, p = s.split("=", 1)
        names.append(n)
        data.append(cells(p))
    keys = [(sp, sz) for sp in SPEEDS for sz in SIZES]
    print("cell     " + " ".join(f"{n:>10s}" for n in names))
    for k in keys:
        print(f"{k[0]:3d}/{k[1]:<4d} " + " ".join(f"{d.get(k, np.nan):10.2f}" for d in data))
    common = [k for k in keys if all(k in d for d in data)]
    summ = {}
    for n, d in zip(names, data):
        v = np.array([d[k] for k in common])
        summ[n] = {"mean": float(v.mean()), "median": float(np.median(v)), "le1": int((v <= 1).sum()),
                   "n": len(v), "max": float(v.max())}
        print(f"{n:>10s}: mean {v.mean():6.2f}  median {np.median(v):5.2f}  <=1 %: {(v <= 1).sum()}/{len(v)}  max {v.max():.1f}")
    if a.tex:
        L = [r"\begin{table}[H]\centering\scriptsize",
             r"\caption{" + a.title + r": eval error \% per coarse cell (speed/size), first non-anchor visit. Bottom: "
             r"mean, median and cells $\le$1\,\% over the cells all runs share.}",
             r"\label{" + (a.label or "tab:cmp" + "".join(ch for ch in a.title.lower() if ch.isalnum())) + "}",
             r"\begin{tabular}{l" + "r" * len(names) + r"}\toprule",
             "cell & " + " & ".join(names) + r"\\\midrule"]
        for k in keys:
            vals = [d.get(k, np.nan) for d in data]
            best = np.nanmin(vals) if np.isfinite(vals).any() else np.nan
            L.append(f"{k[0]}/{k[1]} & " + " & ".join(
                "--" if not np.isfinite(x) else (rf"\textbf{{{x:.2f}}}" if x == best and len(names) > 1 else f"{x:.2f}")
                for x in vals) + r"\\")
        L.append(r"\midrule")
        L.append("mean & " + " & ".join(f"{summ[n]['mean']:.2f}" for n in names) + r"\\")
        L.append("median & " + " & ".join(f"{summ[n]['median']:.2f}" for n in names) + r"\\")
        L.append(r"$\le$1\,\% & " + " & ".join(f"{summ[n]['le1']}/{summ[n]['n']}" for n in names) + r"\\")
        L.append(r"\bottomrule\end{tabular}\end{table}")
        Path(a.tex).write_text("\n".join(L) + "\n", encoding="utf-8")
    if a.fig:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(1, len(SPEEDS), figsize=(14, 3.2), sharey=True)
        for j, sp in enumerate(SPEEDS):
            for n, d in zip(names, data):
                axs[j].plot(SIZES, [max(d.get((sp, sz), np.nan), 0.01) for sz in SIZES], "o-", label=n)
            axs[j].set_yscale("log")
            axs[j].axhline(1.0, color="0.6", lw=0.8, ls="--")
            axs[j].set_title(f"speed {sp}", fontsize=9)
            axs[j].set_xlabel("size %")
        axs[0].set_ylabel("eval error % (log)")
        axs[-1].legend(fontsize=7)
        fig.suptitle(a.title, fontsize=10)
        fig.tight_layout()
        fig.savefig(a.fig, dpi=130)


if __name__ == "__main__":
    main()
