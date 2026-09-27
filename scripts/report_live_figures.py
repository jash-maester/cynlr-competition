"""Figures for the live-app LaTeX report (reports/latex/): command lag, the exploration fix, exp7 steady state.

    uv run python scripts/report_live_figures.py --data data/online --out reports/latex/figs

Inputs are copies of the Windows run directories (metrics.csv, events.jsonl) and one hourly session log of
overnight2 (packets/commands parquet) for the lag analysis.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def read_metrics(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(r: dict, k: str) -> float:
    try:
        return float(r[k])
    except (KeyError, ValueError, TypeError):
        return float("nan")


def lag_figure(log_dir: Path, out: Path) -> dict:
    """Age of the command the app displays, per packet (most recent command explaining bytes 8-15 on both axes)."""
    import matplotlib.pyplot as plt
    import pyarrow.parquet as pq

    c = {k: np.asarray(v) for k, v in pq.read_table(log_dir / "commands.parquet").to_pydict().items()}
    p = {k: np.asarray(v) for k, v in pq.read_table(log_dir / "packets.parquet").to_pydict().items()}
    m = c["kind"] == "P"
    tc, cx, cy = c["t_send_us"][m], c["a"][m].astype(int), c["b"][m].astype(int)
    tp, gx, gy, fx, fy = p["t_arrival_us"], p["gx"], p["gy"], p["f8"], p["f9"]
    W = 400
    jend = np.searchsorted(tc, tp) - 1
    ages = np.full(len(tp), np.nan)
    moving = np.zeros(len(tp), bool)
    for i in range(len(tp)):
        j = jend[i]
        if j < W:
            continue
        hit = (np.abs(gx[i] - cx[j - W:j + 1]) == fx[i]) & (np.abs(gy[i] - cy[j - W:j + 1]) == fy[i])
        if hit.any():
            k = np.flatnonzero(hit)[-1]
            ages[i] = (tp[i] - tc[j - W + k]) / 1000
            moving[i] = cx[j - W + k] != 593
    rel = (tp - tp[0]) / 60e6
    sel = ~np.isnan(ages) & moving
    early, late = sel & (rel < 3), sel & (rel >= 5)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    bins = np.logspace(0, 3.5, 60)
    ax[0].hist(ages[early], bins=bins, alpha=0.7, label="echo / eval windows (min 0-3)", density=True)
    ax[0].hist(ages[late], bins=bins, alpha=0.7, label="train windows (min 5-60)", density=True)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("age of the displayed command [ms]")
    ax[0].set_ylabel("density")
    ax[0].legend(fontsize=7)
    xs, med = [], []
    for k in range(0, 60, 5):
        s = sel & (rel >= k) & (rel < k + 5)
        if s.sum():
            xs.append(k + 2.5)
            med.append(np.median(ages[s]))
    ax[1].plot(xs, med, "o-")
    ax[1].set_xlabel("minute of the hour")
    ax[1].set_ylabel("median age [ms]")
    ax[1].set_yscale("log")
    fig.tight_layout()
    fig.savefig(out / "lag_train_vs_echo.pdf")
    plt.close(fig)
    return {"median_early_ms": float(np.median(ages[early])), "median_late_ms": float(np.median(ages[late])),
            "n_early": int(early.sum()), "n_late": int(late.sum())}


def exploration_figure(data: Path, out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True)
    for run, lab in (("exp6_lownoise", "exp6: no prior (learned noise inflates)"),
                     ("exp7_prior", "exp7: prior_weight = 1")):
        rows = [r for r in read_metrics(data / run / "metrics.csv") if fnum(r, "interval_s") > 5
                and r["mode"] in ("train", "echo", "eval")]
        t = np.array([fnum(r, "elapsed_s") for r in rows]) / 60
        ax[0].plot(t, [fnum(r, "hit_pct") for r in rows], "o-", ms=3, label=lab)
        ax[1].plot(t, [40 * fnum(r, "a_std_x") for r in rows], "o-", ms=3, label=lab)
    ax[0].set_ylabel("hit % (30 s)")
    ax[0].set_ylim(0, 102)
    ax[1].set_ylabel("action spread x [px]")
    ax[1].set_xlabel("minutes since run start")
    ax[1].set_xlim(0, 20)
    ax[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "exploration_prior.pdf")
    plt.close(fig)


def exp7_figure(data: Path, out: Path) -> dict:
    import matplotlib.pyplot as plt

    rows = [r for r in read_metrics(data / "exp7_prior" / "metrics.csv") if fnum(r, "packets") > 0]
    t = np.array([fnum(r, "elapsed_s") for r in rows]) / 60
    err = 100 - np.array([fnum(r, "hit_pct") for r in rows])
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for mode, c in (("train", "C0"), ("eval", "C2"), ("echo", "C1"), ("probe", "C3")):
        m = np.array([r["mode"] == mode for r in rows])
        ax.plot(t[m], err[m], "o", ms=3, color=c, label=mode)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.text(t.max() * 0.98, 1.3, "target 1 %", ha="right", fontsize=7)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(0, 150)
    ax.set_ylabel("error % (per metrics row)")
    ax.set_xlabel("minutes since run start")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(out / "exp7_error.pdf")
    plt.close(fig)
    pk = np.array([fnum(r, "packets") for r in rows])
    hit = np.array([fnum(r, "hit_pct") for r in rows]) / 100
    late = t > 575 / 60
    return {"error_all": 100 * (1 - (hit * pk).sum() / pk.sum()),
            "error_after_settle": 100 * (1 - (hit[late] * pk[late]).sum() / pk[late].sum()), "minutes": float(t.max())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/online")
    ap.add_argument("--out", default="reports/latex/figs")
    ap.add_argument("--lag-log", default="data/online/overnight2/log/20260926_173001")
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    print("lag", lag_figure(Path(a.lag_log), out))
    exploration_figure(data, out)
    print("exp7", exp7_figure(data, out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
