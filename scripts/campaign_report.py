"""Campaign report: every live run in data/online/ as LaTeX tables and comparison charts.

    uv run python scripts/campaign_report.py --data data/online --fig-dir reports/latex/figs \
        --tex reports/latex/campaign_tables.tex --json reports/campaign_runs.json

Per run (from metrics.csv, pooled over rows weighted by packets): start / end (IST; runs stamped by the laptop's
old Pacific clock, i.e. before 27 Sep 01:00 laptop time, are shifted by +12:30), duration, packets, error % overall
and per mode (train / eval / echo), and the configuration highlights (speed, size, lead, exploration T, residual
tolerance scaling, fast offset, perturbations, sweep kind). Figures: the day's timeline of error per run, and grouped
comparison bars (steady runs, decay tuning, small targets, slow speeds, speed-500 row with / without the scaled
residual, informed vs blind sweep cells).
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import yaml

GROUPS = [  # (group, run-name prefixes, title)
    ("early", ("overnight2", "overnight3", "exp4", "exp6", "exp7"), "Early live runs and fixes"),
    ("bench", ("adapt_",), "Adaptation benchmark arms"),
    ("steady", ("steady_150", "fast101_base", "steady_lead"), "Steady runs at the fastest pace"),
    ("tune", ("tune_decay_",), "Exploration-decay tuning"),
    ("small", ("small_size_",), "Small targets (fastest pace)"),
    ("slow", ("slow_",), "Slow speeds"),
    ("sweep", ("sweep_",), "Speed x size sweeps"),
    ("row500", ("row500_",), "Speed-500 row: residual scaling"),
    ("outliers", ("outliers_",), "Outlier re-run"),
    ("lead", ("row500b_",), "Speed-500 lead predictors"),
    ("case", ("cs_",), "Worst-case studies (interleaved lead variants)"),
    ("retention", ("retention_",), "Retention (frozen agent)"),
    ("b500", ("b500_",), "Speed-500 blind diagnosis (same 6 cells)"),
    ("ybox", ("ybox_",), "Vertical box-limit test"),
]
PT_CUTOFF = "2026-09-27T01:00:00"


def ist(wall: str) -> datetime:
    t = datetime.fromisoformat(wall)
    return t + timedelta(hours=12, minutes=30) if wall < PT_CUTOFF else t


def group_of(name: str) -> str:
    for g, prefixes, _ in GROUPS:
        if any(name.startswith(p) for p in prefixes):
            return g
    return "other"


def pooled(rows: list[dict], mode: str | None = None) -> tuple[float | None, int]:
    rr = [r for r in rows if (mode is None or r.get("mode") == mode)]
    pk = sum(float(r["packets"]) for r in rr)
    if pk <= 0:
        return None, 0
    h = sum(float(r["hit_pct"]) * float(r["packets"]) / 100 for r in rr if r["hit_pct"] not in ("", "nan"))
    return round(100 * (1 - h / pk), 2), int(pk)


def highlights(cfg: dict) -> dict:
    app, sw = cfg.get("app", {}), cfg.get("sweep") or {}
    ex = cfg.get("explore") or {}
    pert = (cfg.get("perturb") or {}).get("schedule") or []
    return {"speed": app.get("speed"), "size": app.get("size"),
            "lead": bool((cfg.get("lead") or {}).get("enabled", False)),
            "explore_T": ex.get("t_decay_s") if ex.get("enabled") else None,
            "tol_scale": (cfg.get("action") or {}).get("tol_scale", 0.0),
            "fast": bool((cfg.get("adapt") or {}).get("enabled", False)),
            "prior": (cfg.get("sac") or {}).get("prior_weight", 0.0),
            "perturb": len(pert), "sweep": ("blind " if sw.get("blind") else "") + str(sw.get("grid", "")) if sw else ""}


def collect(data: Path) -> list[dict]:
    out = []
    for d in sorted(p for p in data.iterdir() if (p / "metrics.csv").exists()):
        with open(d / "metrics.csv", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("packets") not in (None, "", "0") and float(r["packets"]) > 0]
        if not rows:
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) if (d / "config.yaml").exists() else {}
        t0, t1 = ist(rows[0]["wall"]), ist(rows[-1]["wall"])
        e_all, pk = pooled(rows)
        rec = {"run": d.name, "group": group_of(d.name), "start_ist": t0.strftime("%d %H:%M"),
               "end_ist": t1.strftime("%d %H:%M"), "minutes": round((t1 - t0).total_seconds() / 60, 1),
               "packets": pk, "error": e_all, "_t0": t0.isoformat()}
        for m in ("train", "eval", "echo"):
            rec[f"error_{m}"] = pooled(rows, m)[0]
        rec.update(highlights(cfg or {}))
        out.append(rec)
    out.sort(key=lambda r: r["_t0"])
    return out


def fmt(v, nd=2) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if isinstance(v, bool):
        return "yes" if v else "--"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def tex_tables(runs: list[dict]) -> str:
    L = []
    for g, _, title in GROUPS:
        rr = [r for r in runs if r["group"] == g]
        if not rr:
            continue
        L += [r"\begin{table}[H]\centering\scriptsize", r"\caption{" + title + r" (times IST, error \% pooled over "
              r"packets).}", r"\begin{tabular}{lrrrrrrrrl}\toprule",
              r"Run & start & min & packets & error & train & eval & echo & speed/size & method\\\midrule"]
        for r in rr:
            if r["sweep"]:  # sweeps and cell lists visit many settings: the start cell is not "the" setting
                setting = "row 500" if r["run"].startswith("row500") else ("5 cells" if "cells" in r["sweep"] else "grid")
            else:
                setting = f"{r['speed']}/{fmt(r['size'], 0)}" if r["speed"] else "--"
            meth = ", ".join(x for x in (
                "lead" if r["lead"] else "", f"T{r['explore_T']:.0f}" if r["explore_T"] else "",
                "tol-scaled" if r["tol_scale"] else "", "fast offset" if r["fast"] else "",
                f"{r['perturb']} perturb." if r["perturb"] else "", r["sweep"]) if x)
            L.append(" & ".join([r["run"].replace("_", r"\_"), r["start_ist"], fmt(r["minutes"], 0), str(r["packets"]),
                                 fmt(r["error"]), fmt(r["error_train"]), fmt(r["error_eval"]), fmt(r["error_echo"]),
                                 setting, meth or "--"]) + r"\\")
        L += [r"\bottomrule\end{tabular}\end{table}", ""]
    return "\n".join(L)


def figures(runs: list[dict], fig_dir: Path, reports: Path) -> list[tuple[str, str]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    out = []
    colours = dict(zip([g for g, _, _ in GROUPS], plt.get_cmap("tab20").colors[::2] + plt.get_cmap("tab20").colors[1::2]))
    # 1. timeline
    fig, ax = plt.subplots(figsize=(12, 4.2))
    x = np.arange(len(runs))
    for i, r in enumerate(runs):
        ax.bar(i, max(r["error"] or 0, 0.01), color=colours.get(r["group"], "0.5"))
        if r["error_eval"] is not None:
            ax.plot(i, max(r["error_eval"], 0.01), "k_", ms=12)
    ax.set_yscale("log")
    ax.axhline(1, color="k", lw=0.8, ls=":")
    ax.set_xticks(x, [r["run"] for r in runs], rotation=75, fontsize=6)
    ax.set_ylabel("error % (bar: whole run; tick: eval)")
    for g, _, title in GROUPS:
        if any(r["group"] == g for r in runs):
            ax.bar(0, 0, color=colours[g], label=title)
    ax.legend(fontsize=6, ncol=3)
    ax.set_title("All live runs in time order (log scale; dotted: 1 % target)", fontsize=9)
    fig.tight_layout()
    f = fig_dir / "campaign_timeline.png"
    fig.savefig(f, dpi=130)
    plt.close(fig)
    out.append((f.name, ("Every live run in time order: error over the whole run (bars) and under deterministic "
                        "evaluation (black ticks), log scale; dotted line: the 1\\,\\% target.")))
    # 2. grouped comparisons
    panels = [("steady", "Steady runs"), ("tune", "Decay tuning"), ("small", "Small targets"), ("slow", "Slow speeds"),
              ("retention", "Retention")]
    panels = [(g, t) for g, t in panels if any(r["group"] == g for r in runs)]
    if panels:
        fig, axs = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6))
        for ax, (g, t) in zip(np.atleast_1d(axs), panels):
            rr = [r for r in runs if r["group"] == g]
            xs = np.arange(len(rr))
            w = 0.27
            for k, (m, c) in enumerate((("error_train", "C0"), ("error_eval", "C2"), ("error_echo", "C1"))):
                vals = [max(r[m], 0.01) if r[m] is not None else np.nan for r in rr]  # no window: no bar
                if g == "retention" and m == "error_train":
                    vals = [np.nan for _ in rr]  # frozen agent: its few "train" packets are start-up transients
                ax.bar(xs + (k - 1) * w, vals, w, color=c, label=m.split("_")[1])
            ax.set_yscale("log")
            ax.axhline(1, color="k", lw=0.7, ls=":")
            labels = ["frozen" if g == "retention" else r["run"].replace(g + "_", "").replace("tune_decay_", "T=")
                      for r in rr]
            ax.set_xticks(xs, labels, rotation=45, fontsize=7)
            ax.set_title(t, fontsize=9)
        np.atleast_1d(axs)[0].set_ylabel("error % (log)")
        np.atleast_1d(axs)[0].legend(fontsize=7)
        fig.tight_layout()
        f = fig_dir / "campaign_groups.png"
        fig.savefig(f, dpi=130)
        plt.close(fig)
        out.append((f.name, ("Error per run and mode within each experiment group (train, eval = deterministic policy, "
                            "echo = plain copying), log scale.")))
    # 3. speed-500 row: base vs scaled, per size (from the sweep-report JSONs)
    rb, rs = reports / "row500_base.json", reports / "row500_scaled.json"
    if rb.exists() and rs.exists():
        b, s = json.loads(rb.read_text()), json.loads(rs.read_text())
        sizes = [c["size"] for c in b]
        fig, ax = plt.subplots(figsize=(7, 3.6))
        xs = np.arange(len(sizes))
        for k, (lab, cells, key, col) in enumerate((("eval, full range", b, "err_eval", "C3"),
                                                    ("eval, tol-scaled", s, "err_eval", "C2"),
                                                    ("echo", b, "err_echo", "C1"))):
            ax.bar(xs + (k - 1) * 0.27, [c[key] if c[key] is not None else np.nan for c in cells], 0.27, color=col,
                   label=lab)
        ax.set_xticks(xs, [f"size {z:.0f}\n2T {c['tol_2T']}" for z, c in zip(sizes, b)], fontsize=7)
        ax.set_ylabel("error %")
        ax.set_title("Speed 500: SAC residual range 40 px vs min(40, 2T)", fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        f = fig_dir / "campaign_row500.png"
        fig.savefig(f, dpi=130)
        plt.close(fig)
        out.append((f.name, ("Speed 500, per size: deterministic-policy error with the full residual range and with "
                            "the tolerance-scaled range, against echo.")))
    # 4. informed vs blind on the coarse cells
    fi, fb = reports / "sweep_full.json", reports / "sweep_coarse_blind.json"
    if fi.exists() and fb.exists():
        inf, bl = json.loads(fi.read_text()), json.loads(fb.read_text())
        key = {(c["speed"], c["size"]): c for c in inf if not (c["anchor"] and c["i"] > 1)}
        speeds = sorted({c["speed"] for c in bl})
        sizes = sorted({c["size"] for c in bl})
        D = np.full((len(speeds), len(sizes)), np.nan)
        for c in bl:
            if c["anchor"] and c["i"] > 1:
                continue
            k = key.get((c["speed"], c["size"]))
            if k and k["err_eval"] is not None and c["err_eval"] is not None:
                D[speeds.index(c["speed"]), sizes.index(c["size"])] = c["err_eval"] - k["err_eval"]
        fig, ax = plt.subplots(figsize=(6, 4))
        lim = np.nanmax(np.abs(D)) if np.isfinite(D).any() else 1
        im = ax.imshow(D, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower", aspect="auto")
        for (yi, xi), v in np.ndenumerate(D):
            if not np.isnan(v):
                ax.text(xi, yi, f"{v:+.1f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(sizes)), [f"{s:.0f}" for s in sizes])
        ax.set_yticks(range(len(speeds)), [str(s) for s in speeds])
        ax.set_xlabel("size %")
        ax.set_ylabel("speed")
        ax.set_title("Blind minus informed eval error (points)", fontsize=9)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        f = fig_dir / "campaign_blind_minus_informed.png"
        fig.savefig(f, dpi=130)
        plt.close(fig)
        out.append((f.name, ("Cost of not being told the setting: blind-sweep eval error minus the informed full sweep's, "
                            "per coarse cell (red = worse when blind).")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/online")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--fig-dir", default="reports/latex/figs")
    ap.add_argument("--tex", default="reports/latex/campaign_tables.tex")
    ap.add_argument("--json", default="reports/campaign_runs.json")
    a = ap.parse_args()
    runs = collect(Path(a.data))
    figs = figures(runs, Path(a.fig_dir), Path(a.reports))
    body = tex_tables(runs)
    for fn, cap in figs:
        if fn == "campaign_row500.png":
            continue  # shown in the speed-500 section, not repeated in the inventory
        body += "\n".join([r"\begin{figure}[H]\centering", r"\includegraphics[width=\linewidth]{figs/" + fn + "}",
                           r"\caption{" + cap + "}", r"\end{figure}", ""])
    Path(a.tex).write_text(body, encoding="utf-8")
    Path(a.json).write_text(json.dumps([{k: v for k, v in r.items() if not k.startswith("_")} for r in runs], indent=1),
                            encoding="utf-8")
    for r in runs:
        print(f"{r['start_ist']} {r['run']:22s} {r['minutes']:6.1f} min  err {fmt(r['error'])}  train {fmt(r['error_train'])}"
              f"  eval {fmt(r['error_eval'])}  echo {fmt(r['error_echo'])}")


if __name__ == "__main__":
    main()
