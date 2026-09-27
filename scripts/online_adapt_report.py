"""Adaptation benchmark report (plans/11) from the online actor's logs: error %, miss episodes, recovery after kicks,
adaptation curves after persistent shifts, and arm A vs B.

    uv run python scripts/online_adapt_report.py runs/online/adapt_A_clean runs/online/adapt_B_early \
        --out reports/ADAPTATION_BENCHMARK.md --fig-dir reports/figures/adapt

Clock alignment: packets and commands carry perf-counter microseconds, the perturbation schedule uses the run's
schedule clock (seconds). The scheduled kicks (60-90 px for 250 ms) are unmistakable in the command offset
(command - green snapshot - size offset), so the report detects kick onsets in the command log and takes the clock
shift that matches the most scheduled kicks within 60 ms (typically all of them). Everything else is then placed on
the schedule clock.

Definitions (all from the packet stream; one "cycle" = one decision = one new command, ~50 ms):
* error % - share of packets whose ex or ey flag is set (the app's per-packet miss).
* miss episode - a maximal run of error packets; its length in ms and in decisions.
* reacquire time (kicks) - from the end of the kick to the first of 5 consecutive hit packets.
* adaptation time (shifts) - from the shift onset to the first time the 10 s rolling hit rate reaches 90 % of the
  reference and stays there for 10 s ("never" if not within the 180 s train phase). The reference is the hit rate
  of the kick phase at the start of the block (same app setting and pace, no persistent shift), without the 0.5 s
  after each kick onset; each shift's own preceding window is not used because it still holds the previous shift's
  eval / echo control windows.
* learning gain (shifts) - hit % under deterministic eval minus hit % of echo under the same shift.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chase.online.common import load_config
from chase.online.perturb import expand

OFF = 8  # size offset at size 50 (the agent's own setting; blind to 'C' changes)


def load_logs(run: Path) -> tuple[dict, dict]:
    import pyarrow.parquet as pq

    pk, cm = [], []
    for d in sorted((run / "log").glob("2*")):
        if (d / "packets.parquet").exists():
            pk.append(pq.read_table(d / "packets.parquet").to_pydict())
            cm.append(pq.read_table(d / "commands.parquet").to_pydict())
    if not pk:
        raise SystemExit(f"{run}: no closed session logs (the run must have ended)")
    P = {k: np.concatenate([np.asarray(p[k]) for p in pk]) for k in pk[0]}
    C = {k: np.concatenate([np.asarray(c[k]) for c in cm]) for k in cm[0]}
    m = C["kind"] == "P"
    C = {k: v[m] for k, v in C.items()}
    return P, C


def command_offsets(P: dict, C: dict) -> np.ndarray:
    """|command - green snapshot at send - size offset| per command (px)."""
    j = np.searchsorted(P["t_arrival_us"], C["t_send_us"]) - 1
    j = np.clip(j, 0, len(P["t_arrival_us"]) - 1)
    return np.hypot(C["a"] - P["gx"][j] - OFF, C["b"] - P["gy"][j] - OFF)


def align(P: dict, C: dict, kicks_sched: list[float]) -> tuple[float, int]:
    """Shift s (seconds) with schedule_time = perf_s - s, from kick onsets in the command offsets."""
    off = command_offsets(P, C)
    t = C["t_send_us"] / 1e6
    big = off > 50
    on = t[1:][big[1:] & ~big[:-1]]
    # collapse onsets closer than 0.5 s (one kick spans several decisions)
    keep = [on[0]] if len(on) else []
    for x in on[1:]:
        if x - keep[-1] > 0.5:
            keep.append(x)
    on = np.asarray(keep)
    best, best_n = 0.0, -1
    ks = np.asarray(kicks_sched)
    for o in on:
        for k in ks:
            s = o - k
            n = int(sum(np.min(np.abs(on - (kk + s))) < 0.06 for kk in ks))
            if n > best_n:
                best, best_n = s, n
    # refine: median residual over matched kicks
    res = [on[np.argmin(np.abs(on - (kk + best)))] - (kk + best) for kk in ks
           if np.min(np.abs(on - (kk + best))) < 0.06]
    return best + (float(np.median(res)) if res else 0.0), best_n


def rolling_rate(t: np.ndarray, hit: np.ndarray, t0: float, t1: float, win: float, step: float) -> tuple:
    xs = np.arange(t0, t1, step)
    lo = np.searchsorted(t, xs - win)
    hi = np.searchsorted(t, xs)
    c = np.concatenate([[0], np.cumsum(hit)])
    n = hi - lo
    return xs, np.where(n > 0, (c[hi] - c[lo]) / np.maximum(n, 1), np.nan)


def analyse(run: Path, b0: float = 600.0, k1: float = 780.0, b1: float = 2410.0, tr: float = 180.0) -> dict:
    cfg = load_config(run / "config.yaml")
    blocks = expand(cfg["perturb"]["schedule"], int(cfg["perturb"].get("seed", 0)))
    P, C = load_logs(run)
    bench_kicks = [b.start for b in blocks if b.kind == "kick" and b0 <= b.start < k1]
    shift, n_match = align(P, C, bench_kicks)
    tp = P["t_arrival_us"] / 1e6 - shift
    tc_all = C["t_send_us"] / 1e6 - shift
    chg = np.ones(len(tc_all), bool)  # decisions: commands that differ from the previous one (not the 16 ms resends)
    chg[1:] = (np.diff(C["a"]) != 0) | (np.diff(C["b"]) != 0)
    tc = tc_all[chg]
    hit = (~P["ex"].astype(bool)) & (~P["ey"].astype(bool))
    out: dict = {"run": run.name, "aligned_kicks": f"{n_match}/{len(bench_kicks)}", "packets": len(tp),
                 "span_s": round(float(tp[-1] - tp[0]), 1)}

    def err(m) -> float:
        return round(100.0 * (1 - hit[m].mean()), 2) if m.any() else float("nan")

    out["error_pct_all"] = err(np.ones_like(hit))
    # phases
    def span(a, b):
        return (tp >= a) & (tp < b)
    out["error_pct_warmup"] = err(span(0, b0))
    out["error_pct_bench"] = err(span(b0, b1))
    out["error_pct_tail"] = err(tp >= b1)
    # miss episodes (whole run)
    e = ~hit
    d = np.diff(np.concatenate([[0], e.astype(int), [0]]))
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    dur_ms = (tp[np.minimum(en, len(tp) - 1)] - tp[st]) * 1000
    ncmd = np.searchsorted(tc, tp[np.minimum(en, len(tp) - 1)]) - np.searchsorted(tc, tp[st])
    out["miss_episodes"] = len(st)
    if len(st):
        out["miss_ms_p50_p90_p99"] = [round(float(v)) for v in np.percentile(dur_ms, [50, 90, 99])]
        out["miss_decisions_p50_p90_p99"] = [int(v) for v in np.percentile(ncmd, [50, 90, 99])]
    # kicks: reacquire time after the kick ends
    rec_ms, rec_dec, kick_miss = [], [], []
    for b in blocks:
        if b.kind != "kick":
            continue
        i0 = np.searchsorted(tp, b.end)
        h = hit[i0:i0 + 400]
        run5 = np.convolve(h.astype(int), np.ones(5, int), "valid")
        k = np.flatnonzero(run5 == 5)
        m_during = span(b.start, b.end)
        kick_miss.append(1 - hit[m_during].mean() if m_during.any() else np.nan)
        if len(k):
            t_re = tp[i0 + k[0]]
            rec_ms.append((t_re - b.end) * 1000)
            rec_dec.append(int(np.searchsorted(tc, t_re) - np.searchsorted(tc, b.end)))
    phase = {"warmup": [], "bench": []}
    for b, r, dd in zip([b for b in blocks if b.kind == "kick"], rec_ms, rec_dec):
        phase["bench" if b.start >= b0 else "warmup"].append((r, dd))
    out["kicks"] = len(rec_ms)
    out["kick_miss_during_pct"] = round(100 * float(np.nanmean(kick_miss)), 1) if kick_miss else None
    for ph, v in phase.items():
        if v:
            r = np.array([x[0] for x in v])
            dd = np.array([x[1] for x in v])
            out[f"reacquire_ms_p50_p90_{ph}"] = [round(float(x)) for x in np.percentile(r, [50, 90])]
            out[f"reacquire_decisions_p50_p90_{ph}"] = [int(x) for x in np.percentile(dd, [50, 90])]
    # shifts: adaptation curves
    shifts = []
    for b in blocks:
        name = None
        if b.kind == "bias" and b.start >= b0:
            name = f"bias dx{b.params['dx']:+.0f} dy{b.params['dy']:+.0f}"
        elif b.kind == "delay" and b.start >= b0:
            name = f"delay {b.params['ms']:.0f} ms"
        elif b.kind == "config" and b0 <= b.start < b1 - 1:
            name = f"C speed {b.params['speed']} size {b.params['size']:.0f}"
        if name:
            shifts.append((name, b.start))
    # common reference: the kick phase at the start of the block (same app setting and motion pace as the shifts,
    # no persistent shift yet), without the packets within 0.5 s after each kick onset
    ref_m = span(b0, k1)
    for b in blocks:
        if b.kind == "kick" and b0 <= b.start < k1:
            ref_m &= ~span(b.start, b.end + 0.5)
    ref = float(hit[ref_m].mean()) if ref_m.any() else np.nan
    out["reference_hit_pct"] = round(100 * ref, 1)
    curves = {}
    for name, t0 in shifts:
        base = ref
        ctl = tr / 6.0  # eval and echo control windows (30 s each for a 180 s train phase)
        xs, rr = rolling_rate(tp, hit, t0 + 10, t0 + tr, 10.0, 1.0)
        ok = rr >= 0.9 * base
        t_adapt = None
        for i in range(len(xs)):
            if ok[i] and ok[i:i + 10].all() and i + 10 <= len(xs):
                t_adapt = float(xs[i] - t0 - 10)  # window start
                break
        first10 = hit[span(t0, t0 + 10)].mean() if span(t0, t0 + 10).any() else np.nan
        last60 = hit[span(t0 + tr - 60, t0 + tr)].mean() if span(t0 + tr - 60, t0 + tr).any() else np.nan
        ev = hit[span(t0 + tr, t0 + tr + ctl)].mean() if span(t0 + tr, t0 + tr + ctl).any() else np.nan
        ec = hit[span(t0 + tr + ctl, t0 + tr + 2 * ctl)].mean() if span(t0 + tr + ctl, t0 + tr + 2 * ctl).any() else np.nan
        dec = int(np.searchsorted(tc, t0 + t_adapt) - np.searchsorted(tc, t0)) if t_adapt is not None else None
        curves[name] = {"baseline_hit_pct": round(100 * base, 1), "gain_eval_minus_echo": round(100 * (ev - ec), 1), "first_10s_hit_pct": round(100 * first10, 1),
                        "last_60s_train_hit_pct": round(100 * last60, 1), "eval_hit_pct": round(100 * ev, 1),
                        "echo_hit_pct": round(100 * ec, 1),
                        "adapt_s": None if t_adapt is None else round(t_adapt, 1), "adapt_decisions": dec}
        xs5, r5 = rolling_rate(tp, hit, t0 - 30, t0 + tr + 2 * ctl, 5.0, 1.0)
        curves[name]["_curve"] = (xs5 - t0, r5)
    out["shifts"] = curves
    # learner updates over the run (for "updates to adapt")
    lm = run / "learner_metrics.csv"
    if lm.exists():
        with open(lm, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows:
            out["learner_updates_end"] = int(float(rows[-1]["updates"]))
            out["updates_per_s"] = round(float(np.median([float(r["updates_per_s"]) for r in rows[-10:]])), 1)
    return out


def _f(v, nd=1) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if isinstance(v, list):
        return " / ".join(_f(x, nd) for x in v)
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def tex_results(res: list[dict], fig_dir: str | None) -> str:
    """LaTeX fragment: overview table, kick recovery, shift adaptation, curves figure."""
    arms = [r["run"].replace("_", r"\_") for r in res]
    L = [r"\subsection{Results}", r"\begin{table}[H]\centering\small",
         r"\caption{Error rate, miss episodes and recovery after kicks. Cycle = decision ($\approx$50\,ms).}",
         r"\label{tab:bench_overview}", r"\begin{tabular}{l" + "r" * len(res) + "}\\toprule",
         "Metric & " + " & ".join(arms) + r"\\\midrule"]
    rows = [("Error \\% whole run", "error_pct_all"), ("Error \\% first 10 min", "error_pct_warmup"),
            ("Error \\% benchmark block", "error_pct_bench"), ("Error \\% after the block", "error_pct_tail"),
            ("Miss episodes", "miss_episodes"), ("Miss length p50/p90/p99 [ms]", "miss_ms_p50_p90_p99"),
            ("Miss length p50/p90/p99 [cycles]", "miss_decisions_p50_p90_p99"),
            ("Misses during a kick [\\%]", "kick_miss_during_pct"),
            ("Reacquire after kick p50/p90 [ms], first 10 min", "reacquire_ms_p50_p90_warmup"),
            ("Reacquire after kick p50/p90 [ms], block", "reacquire_ms_p50_p90_bench"),
            ("Reacquire after kick p50/p90 [cycles], block", "reacquire_decisions_p50_p90_bench"),
            ("Learner updates at the end", "learner_updates_end"), ("Kicks aligned", "aligned_kicks")]
    for lab, k in rows:
        L.append(lab + " & " + " & ".join(_f(r.get(k), 2 if "error" in k else 1) for r in res) + r"\\")
    L += [r"\bottomrule\end{tabular}\end{table}", ""]
    L += [r"\begin{table}[H]\centering\small",
          (r"\caption{Persistent shifts. Base = the arm's reference (its kick phase). Hit \% in the shift's first 10\,s, in the "
          r"last 60\,s of the 180\,s train phase, then under deterministic eval and under echo (same shift). Adapt = "
          r"time and cycles until the 10\,s hit rate holds $\ge$90\,\% of the reference for 10\,s (-- = not within 180\,s).}"),
          r"\label{tab:bench_shifts}", r"\begin{tabular}{llrrrrrrr}\toprule",
          r"Shift & Arm & Base & 0--10\,s & last 60\,s & Eval & Echo & Adapt [s] & [cycles]\\\midrule"]
    for name in res[0]["shifts"]:
        for r, arm in zip(res, arms):
            c = r["shifts"].get(name)
            if not c:
                continue
            L.append(" & ".join([name.replace("_", r"\_"), arm] + [_f(c[k]) for k in (
                "baseline_hit_pct", "first_10s_hit_pct", "last_60s_train_hit_pct", "eval_hit_pct", "echo_hit_pct",
                "adapt_s", "adapt_decisions")]) + r"\\")
        L.append(r"\addlinespace")
    L += [r"\bottomrule\end{tabular}\end{table}", ""]
    if fig_dir:
        L += [r"\begin{figure}[H]\centering", r"\includegraphics[width=\linewidth]{" + Path(fig_dir).name + "/adapt_curves.png}",
              (r"\caption{Hit rate (5\,s windows) around each persistent shift, both arms. Light grey: deterministic eval; "
              r"dark grey: echo control.}"), r"\label{fig:adapt}", r"\end{figure}"]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fig-dir", default=None)
    ap.add_argument("--bench-from", type=float, default=600.0, help="schedule s where the benchmark block starts")
    ap.add_argument("--kicks-to", type=float, default=780.0, help="end of the benchmark kick train (alignment)")
    ap.add_argument("--bench-to", type=float, default=2410.0)
    ap.add_argument("--train-s", type=float, default=180.0, help="train phase of each shift block")
    ap.add_argument("--tex", default=None, help="also write the results as a LaTeX fragment (tables + figure)")
    a = ap.parse_args()
    res = [analyse(Path(r), a.bench_from, a.kicks_to, a.bench_to, a.train_s) for r in a.runs]
    lines = ["# Adaptation benchmark on the live app", "",
             ("Generated by `scripts/online_adapt_report.py` from the runs' packet/command logs (TCP only). Protocol "
              "and definitions: plans/11 and the script docstring. A cycle = one decision (~50 ms)."), ""]
    names = [r["run"] for r in res]
    keys = ["aligned_kicks", "packets", "span_s", "reference_hit_pct", "error_pct_all", "error_pct_warmup", "error_pct_bench",
            "error_pct_tail", "miss_episodes", "miss_ms_p50_p90_p99", "miss_decisions_p50_p90_p99", "kicks",
            "kick_miss_during_pct", "reacquire_ms_p50_p90_warmup", "reacquire_decisions_p50_p90_warmup",
            "reacquire_ms_p50_p90_bench", "reacquire_decisions_p50_p90_bench", "learner_updates_end", "updates_per_s"]
    lines += ["## Overview", "", "| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(str(r.get(k, "")) for r in res) + " |")
    lines += ["", "## Persistent shifts (180 s train, then 30 s eval and 30 s echo under the same shift)", ""]
    cols = ["baseline_hit_pct", "first_10s_hit_pct", "last_60s_train_hit_pct", "eval_hit_pct", "echo_hit_pct",
            "gain_eval_minus_echo", "adapt_s", "adapt_decisions"]
    lines += ["| shift | run | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for name in res[0]["shifts"]:
        for r in res:
            c = r["shifts"].get(name)
            if c:
                lines.append(f"| {name} | {r['run']} | " + " | ".join(str(c[k]) for k in cols) + " |")
    text = "\n".join(lines) + "\n"
    if a.fig_dir:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fd = Path(a.fig_dir)
        fd.mkdir(parents=True, exist_ok=True)
        shifts = list(res[0]["shifts"])
        fig, axs = plt.subplots(len(shifts), 1, figsize=(8, 2.2 * len(shifts)), sharex=True)
        for ax, name in zip(np.atleast_1d(axs), shifts):
            for r in res:
                c = r["shifts"].get(name)
                if c:
                    x, y = c["_curve"]
                    ax.plot(x, 100 * y, label=r["run"])
            ax.axvspan(a.train_s, a.train_s * 7 / 6, color="0.9")
            ax.axvspan(a.train_s * 7 / 6, a.train_s * 8 / 6, color="0.8")
            ax.set_ylabel("hit % (5 s)")
            ax.set_title(name, fontsize=9)
            ax.set_ylim(0, 102)
        np.atleast_1d(axs)[0].legend(fontsize=8)
        np.atleast_1d(axs)[-1].set_xlabel("s from shift onset (grey: eval, dark grey: echo control)")
        fig.tight_layout()
        fig.savefig(fd / "adapt_curves.png", dpi=110)
        text += f"\n![adaptation curves]({Path(a.fig_dir).name}/adapt_curves.png)\n" if a.out else ""
    if a.tex:
        Path(a.tex).write_text(tex_results(res, a.fig_dir), encoding="utf-8")
    for r in res:
        for c in r["shifts"].values():
            c.pop("_curve", None)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
