"""Speed x size sweep report (plans/12): per-cell metrics, heatmaps, comparative line plots, parallel coordinates.

    uv run python scripts/online_sweep_report.py data/online/sweep_coarse --name coarse \
        --fig-dir reports/latex/figs --tex reports/latex/sweep_results.tex

Cells and phase lengths come from the run's config (`sweep:` written by scripts/make_sweep_config.py). The actor's
`clock` event maps packet times (perf-counter us) to the schedule clock. Per cell (t0 = cell start):
    settle [t0, t0+settle) | train [.., +train) | eval [.., +eval) | echo [.., +echo)
* error % per phase (share of packets with a flag set); gain = echo error - eval error,
* adapt_s: from t0 until the 10 s rolling hit rate reaches 90 % of the cell's eval hit rate and holds 10 s,
* pace: green px/s over distinct snapshots (checks the speed click took effect: ~24000 / speed),
* tol_2T: the formula's tolerance for the cell (app scoring).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chase.online.reward import tolerance_T


def load(run: Path):
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    with open(run / "events.jsonl", encoding="utf-8") as f:
        ev = [json.loads(line) for line in f]
    clk = [e for e in ev if e["kind"] == "clock"]
    perf_us, sched0 = clk[0]["perf_us"], clk[0]["sched_s"]
    P, C = [], []
    for d in sorted(glob.glob(str(run / "log" / "2*"))):
        if Path(d, "packets.parquet").exists():
            P.append(pq.read_table(Path(d, "packets.parquet")).to_pydict())
            C.append(pq.read_table(Path(d, "commands.parquet")).to_pydict())
    p = {k: np.concatenate([np.asarray(x[k]) for x in P]) for k in P[0]}
    c = {k: np.concatenate([np.asarray(x[k]) for x in C]) for k in C[0]}
    tp = (p["t_arrival_us"] - perf_us) / 1e6 + sched0
    m = c["kind"] == "P"
    tc = (c["t_send_us"][m] - perf_us) / 1e6 + sched0
    chg = np.ones(len(tc), bool)
    chg[1:] = (np.diff(c["a"][m]) != 0) | (np.diff(c["b"][m]) != 0)
    return cfg, ev, p, tp, tc[chg]


def analyse(run: Path) -> list[dict]:
    cfg, _ev, p, tp, tdec = load(run)
    sw = cfg["sweep"]
    ph = sw["phases_s"]
    hit = (~p["ex"].astype(bool)) & (~p["ey"].astype(bool))
    g = np.stack([p["gx"], p["gy"]], 1).astype(float)
    new = np.ones(len(g), bool)
    new[1:] = np.any(g[1:] != g[:-1], 1)
    ts, gs = tp[new], g[new]
    step, dts = np.hypot(*np.diff(gs, axis=0).T), np.diff(ts)
    c0 = np.concatenate([[0], np.cumsum(hit)])
    out = []
    for cell in sw["cells"]:
        t0 = float(cell["t0"])
        if cell["i"] == 0:  # first cell starts at connect
            t0 = float(tp[0])
        b = [t0, t0 + ph["settle"], t0 + ph["settle"] + ph["train"], t0 + ph["settle"] + ph["train"] + ph["eval"],
             float(cell["t0"]) + ph["settle"] + ph["train"] + ph["eval"] + ph["echo"]]

        def err(a, z):
            s = (tp >= a) & (tp < z)
            return round(100 * (1 - float(hit[s].mean())), 2) if s.sum() > 50 else None

        e_settle, e_train, e_eval, e_echo = err(b[0], b[1]), err(b[1], b[2]), err(b[2], b[3]), err(b[3], b[4])
        mp = (ts[1:] >= b[0] + 5) & (ts[1:] < b[4]) & (dts < 0.2)
        pace = float(step[mp].sum() / dts[mp].sum()) if mp.any() else float("nan")
        adapt = None
        if e_eval is not None:
            target = 0.9 * (1 - e_eval / 100)
            xs = np.arange(b[0] + 10, b[2], 0.5)
            lo, hi = np.searchsorted(tp, xs - 10), np.searchsorted(tp, xs)
            rr = np.where(hi > lo, (c0[hi] - c0[lo]) / np.maximum(hi - lo, 1), np.nan)
            ok = rr >= target
            for i in range(len(xs)):
                if i + 20 <= len(xs) and ok[i:i + 20].all():
                    adapt = round(float(xs[i] - 10 - b[0]), 1)
                    break
        dec = int(np.searchsorted(tdec, b[0] + adapt) - np.searchsorted(tdec, b[0])) if adapt is not None else None
        out.append({"i": cell["i"], "speed": cell["speed"], "size": cell["size"], "anchor": cell["anchor"],
                    "tol_2T": round(2 * tolerance_T(cell["speed"], cell["size"]), 1),
                    "pace_px_s": round(pace, 0), "pace_expected": round(24000 / cell["speed"], 0),
                    "err_settle": e_settle, "err_train": e_train, "err_eval": e_eval, "err_echo": e_echo,
                    "gain": round(e_echo - e_eval, 2) if (e_echo is not None and e_eval is not None) else None,
                    "adapt_s": adapt, "adapt_decisions": dec})
    return out


def grid_of(cells: list[dict], key: str):
    speeds = sorted({c["speed"] for c in cells})
    sizes = sorted({c["size"] for c in cells})
    G = np.full((len(speeds), len(sizes)), np.nan)
    for c in cells:
        if c["anchor"] and c["i"] > 1:
            continue  # repeats: keep the first visit in the grid
        v = c.get(key)
        if v is not None:
            G[speeds.index(c["speed"]), sizes.index(c["size"])] = v
    return speeds, sizes, G


def figures(cells: list[dict], fig_dir: Path, name: str) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    files = []
    # heatmaps
    panels = [("err_eval", "eval error %", "magma_r"), ("err_echo", "echo error %", "magma_r"),
              ("gain", "gain = echo - eval (points)", "RdYlGn"), ("adapt_s", "adaptation time s", "viridis_r"),
              ("pace_px_s", "measured pace px/s", "cividis"), ("tol_2T", "tolerance 2T px", "cividis")]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, (key, title, cmap) in zip(axs.ravel(), panels):
        speeds, sizes, G = grid_of(cells, key)
        im = ax.imshow(G, cmap=cmap, aspect="auto", origin="lower")
        ax.set_xticks(range(len(sizes)), [f"{s:.0f}" for s in sizes])
        ax.set_yticks(range(len(speeds)), [str(s) for s in speeds])
        ax.set_xlabel("size %")
        ax.set_ylabel("speed")
        ax.set_title(title, fontsize=9)
        for (yi, xi), v in np.ndenumerate(G):
            if not np.isnan(v):
                ax.text(xi, yi, f"{v:.0f}" if abs(v) >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=6,
                        color="w" if key in ("err_eval", "err_echo") and v > 40 else "k")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    f = fig_dir / f"sweep_{name}_heatmaps.png"
    fig.savefig(f, dpi=120)
    plt.close(fig)
    files.append(f.name)
    # comparative lines: eval (solid) and echo (dashed) error vs size per speed, and vs speed per size
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    speeds, sizes, Ge = grid_of(cells, "err_eval")
    _, _, Gc = grid_of(cells, "err_echo")
    cm = plt.get_cmap("viridis")
    for k, sp in enumerate(speeds):
        col = cm(k / max(len(speeds) - 1, 1))
        axs[0].plot(sizes, Ge[k], "o-", color=col, label=f"speed {sp}")
        axs[0].plot(sizes, Gc[k], "x--", color=col, alpha=0.5)
    for k, sz in enumerate(sizes):
        col = cm(k / max(len(sizes) - 1, 1))
        axs[1].plot(speeds, Ge[:, k], "o-", color=col, label=f"size {sz:.0f}")
        axs[1].plot(speeds, Gc[:, k], "x--", color=col, alpha=0.5)
    for ax, xl in ((axs[0], "size %"), (axs[1], "speed (samples per segment; 500 = slowest)")):
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(0, 110)
        ax.set_xlabel(xl)
        ax.set_ylabel("error % (solid: eval, dashed: echo)")
        ax.axhline(1, color="k", lw=0.7, ls=":")
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    f = fig_dir / f"sweep_{name}_lines.png"
    fig.savefig(f, dpi=120)
    plt.close(fig)
    files.append(f.name)
    # parallel coordinates (one line per cell, coloured by eval error)
    axes = [("speed", "speed"), ("size", "size %"), ("tol_2T", "2T px"), ("pace_px_s", "pace px/s"),
            ("adapt_s", "adapt s"), ("err_train", "train err %"), ("err_eval", "eval err %"),
            ("err_echo", "echo err %"), ("gain", "gain pts")]
    # a cell that never adapted within its window is drawn at the window length ("not within")
    never = max([c["adapt_s"] for c in cells if c.get("adapt_s") is not None] + [120.0])
    rows = [dict(c, adapt_s=c["adapt_s"] if c.get("adapt_s") is not None else never) for c in cells
            if all(c.get(k) is not None for k, _ in axes if k != "adapt_s")]
    if rows:
        M = np.array([[float(c[k]) for k, _ in axes] for c in rows])
        lo, hi = np.nanmin(M, 0), np.nanmax(M, 0)
        N = (M - lo) / np.where(hi > lo, hi - lo, 1)
        fig, ax = plt.subplots(figsize=(12, 4.8))
        ev = M[:, [k for k, _ in axes].index("err_eval")]
        norm = plt.Normalize(0, max(ev.max(), 1))
        cmap = plt.get_cmap("plasma")
        for n, e in sorted(zip(N, ev), key=lambda t: -t[1]):
            ax.plot(range(len(axes)), n, color=cmap(norm(e)), alpha=0.75, lw=1.3)
        for j, (_, lab) in enumerate(axes):
            ax.axvline(j, color="0.6", lw=0.8)
            ax.text(j, -0.08, f"{lo[j]:.0f}", ha="center", fontsize=7)
            ax.text(j, 1.04, f"{hi[j]:.0f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(axes)), [lab for _, lab in axes], fontsize=8)
        ax.set_yticks([])
        ax.set_ylim(-0.12, 1.1)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        fig.colorbar(sm, ax=ax, label="eval error %")
        ax.set_title("Parallel coordinates: one line per cell (axis min at the bottom, max at the top)", fontsize=9)
        fig.tight_layout()
        f = fig_dir / f"sweep_{name}_parallel.png"
        fig.savefig(f, dpi=120)
        plt.close(fig)
        files.append(f.name)
    return files


def tex(cells: list[dict], name: str, files: list[str]) -> str:
    long = len(cells) > 40  # the full grid: a page-breaking longtable
    cap = (r"Per cell, in visit order (* = anchor repeat). Error \% per phase; gain = echo $-$ eval; adapt = s from "
           r"the change until the 10\,s hit rate holds $\ge$90\,\% of the cell's eval hit rate; pace measured vs "
           r"expected (24000/speed).")
    head = r"\# & speed & size & 2T & pace & exp. & settle & train & eval & echo & gain & adapt\\\midrule"
    L = [r"\subsection{Sweep results (" + name + ")}"]
    if long:
        L += [r"{\scriptsize\begin{longtable}{rrrrrrrrrrrr}", r"\caption{" + cap + r"}\\\toprule", head,
              r"\endfirsthead\toprule", head, r"\endhead"]
    else:
        L += [r"\begin{table}[H]\centering\scriptsize", r"\caption{" + cap + "}",
              r"\begin{tabular}{rrrrrrrrrrrr}\toprule", head]

    def f(v, nd=1):
        return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))

    for c in cells:
        L.append(" & ".join([str(c["i"]) + ("*" if c["anchor"] else ""), str(c["speed"]), f(c["size"], 0),
                             f(c["tol_2T"]), f(c["pace_px_s"], 0), f(c["pace_expected"], 0), f(c["err_settle"]),
                             f(c["err_train"]), f(c["err_eval"]), f(c["err_echo"]), f(c["gain"]), f(c["adapt_s"])])
                 + r"\\")
    L += [r"\bottomrule\end{longtable}}"] if long else [r"\bottomrule\end{tabular}\end{table}"]
    caps = {"heatmaps": "Speed $\\times$ size heatmaps (first visit of each cell): deterministic-policy (eval) error, echo "
                        "error, gain = echo $-$ eval, adaptation time, measured pace, and the tolerance $2T$.",
            "lines": "Error vs size per speed (left) and vs speed per size (right); solid = eval (policy), dashed = echo "
                     "(plain copying). Dotted line: the 1\\,\\% target.",
            "parallel": "Parallel coordinates, one line per cell (axis minimum at the bottom, maximum at the top), "
                        "coloured by eval error."}
    for fn in files:
        key = next((k for k in caps if k in fn), None)
        L += [r"\begin{figure}[H]\centering", r"\includegraphics[width=\linewidth]{figs/" + fn + "}",
              r"\caption{" + (caps[key] if key else fn.replace("_", r"\_")) + "}", r"\end{figure}"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--name", default="coarse")
    ap.add_argument("--fig-dir", default="reports/latex/figs")
    ap.add_argument("--tex", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    cells = analyse(Path(a.run))
    print(" #   speed size   2T   pace/exp  | settle  train   eval   echo |  gain  adapt")
    for c in cells:
        print(f"{c['i']:2d}{'*' if c['anchor'] else ' '} {c['speed']:4d} {c['size']:4.0f} {c['tol_2T']:5.1f} "
              f"{c['pace_px_s']:4.0f}/{c['pace_expected']:4.0f} | {c['err_settle']} {c['err_train']} {c['err_eval']} "
              f"{c['err_echo']} | {c['gain']} {c['adapt_s']}")
    files = figures(cells, Path(a.fig_dir), a.name)
    if a.tex:
        Path(a.tex).write_text(tex(cells, a.name, files), encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(cells, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
