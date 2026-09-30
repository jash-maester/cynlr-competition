"""Case-study report (scripts/make_case_config.py runs): lead variants interleaved in eval blocks at one setting.

    uv run python scripts/case_report.py data/online/cs_100_10 --fig reports/latex/figs/cs_100_10.png \
        --tex reports/latex/cs_100_10_table.tex --json reports/cs_100_10.json

Per block (the first 5 s after a switch are dropped): error % (share of packets with a flag set), misses by green
speed, packets/s, command changes/s and the median age of the command the app displays (backlog check; the
intra-snapshot extrapolation changes the command every 16 ms). Per variant: pooled error over all rounds, and the
paired difference to `base` round by round (mean and standard deviation over rounds).
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

SPEED_BINS = ((0, 300), (300, 450), (450, 600), (600, 100000))


def load(run: Path):
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    with open(run / "events.jsonl", encoding="utf-8") as f:
        clk = next(e for e in (json.loads(line) for line in f) if e["kind"] == "clock")
    P, C = [], []
    for d in sorted(glob.glob(str(run / "log" / "2*"))):
        if Path(d, "packets.parquet").exists():
            P.append(pq.read_table(Path(d, "packets.parquet")).to_pydict())
            C.append(pq.read_table(Path(d, "commands.parquet")).to_pydict())
    p = {k: np.concatenate([np.asarray(x[k]) for x in P]) for k in P[0]}
    c = {k: np.concatenate([np.asarray(x[k]) for x in C]) for k in C[0]}
    m = c["kind"] == "P"
    c = {k: v[m] for k, v in c.items()}
    to_s = lambda us: (us - clk["perf_us"]) / 1e6 + clk["sched_s"]
    return cfg, p, c, to_s(p["t_arrival_us"]), to_s(c["t_send_us"])


def command_age_ms(p, c, sel, max_back: int = 300) -> float:
    """Median age of the most recent command that explains bytes 8-15 on both axes (subsampled)."""
    idx = np.flatnonzero(sel)[::5]
    jend = np.searchsorted(c["t_send_us"], p["t_arrival_us"][idx]) - 1
    ages = []
    for i, j in zip(idx, jend):
        if j < max_back:
            continue
        xs, ys = c["a"][j - max_back:j + 1], c["b"][j - max_back:j + 1]
        hit = (np.abs(p["gx"][i] - xs) == p["f8"][i]) & (np.abs(p["gy"][i] - ys) == p["f9"][i])
        if hit.any():
            k = np.flatnonzero(hit)[-1]
            ages.append((p["t_arrival_us"][i] - c["t_send_us"][j - max_back + k]) / 1000)
    return float(np.median(ages)) if ages else float("nan")


def analyse(run: Path, ref: str | None = None) -> dict:
    cfg, p, c, tp, tc = load(run)
    case = cfg["case"]
    hit = (~p["ex"].astype(bool)) & (~p["ey"].astype(bool))
    g = np.stack([p["gx"], p["gy"]], 1).astype(float)
    new = np.ones(len(g), bool)
    new[1:] = np.any(g[1:] != g[:-1], 1)
    ts, gs = tp[new], g[new]
    v = np.zeros_like(gs)
    v[1:] = np.diff(gs, axis=0) / np.maximum(np.diff(ts), 1e-3)[:, None]
    spd = np.hypot(*v[np.cumsum(new) - 1].T)
    blocks = []
    for b in case["blocks"]:
        sel = (tp >= b["t0"] + 5) & (tp < b["t1"])
        if sel.sum() < 200:
            continue
        cs = (tc >= b["t0"] + 5) & (tc < b["t1"])
        ch = np.count_nonzero((np.diff(c["a"][cs]) != 0) | (np.diff(c["b"][cs]) != 0))
        rec = {**b, "packets": int(sel.sum()), "error": 100 * (1 - float(hit[sel].mean())),
               "pk_s": sel.sum() / (b["t1"] - b["t0"] - 5), "changes_s": ch / (b["t1"] - b["t0"] - 5),
               "cmd_age_ms": command_age_ms(p, c, sel)}
        for lo, hi in SPEED_BINS:
            m = sel & (spd >= lo) & (spd < hi)
            rec[f"err_{lo}"] = 100 * (1 - float(hit[m].mean())) if m.sum() > 30 else float("nan")
            rec[f"n_{lo}"] = int(m.sum())
        blocks.append(rec)
    variants = list(case["variants"])
    out = {"setting": f"{case['speed']}/{case['size']:.0f}", "blocks": blocks, "variants": {}}
    ref = ref or ("base" if "base" in variants else variants[0])  # the reference for the paired differences
    out["ref"] = ref
    base_by_round = {b["round"]: b["error"] for b in blocks if b["variant"] == ref}
    for v in variants:
        bb = [b for b in blocks if b["variant"] == v]
        if not bb:
            continue
        pk = sum(b["packets"] for b in bb)
        err = sum(b["error"] * b["packets"] for b in bb) / pk
        diffs = [b["error"] - base_by_round[b["round"]] for b in bb if b["round"] in base_by_round]
        rec = {"error": err, "rounds": [round(b["error"], 2) for b in sorted(bb, key=lambda b: b["round"])],
               "diff_mean": float(np.mean(diffs)) if diffs else float("nan"),
               "diff_sd": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else float("nan"),
               "better_rounds": int(sum(d < 0 for d in diffs)), "n_rounds": len(diffs),
               "pk_s": float(np.mean([b["pk_s"] for b in bb])), "changes_s": float(np.mean([b["changes_s"] for b in bb])),
               "cmd_age_ms": float(np.nanmedian([b["cmd_age_ms"] for b in bb]))}
        for lo, _ in SPEED_BINS:
            n = sum(b[f"n_{lo}"] for b in bb)
            rec[f"err_{lo}"] = (sum(b[f"err_{lo}"] * b[f"n_{lo}"] for b in bb if b[f"n_{lo}"] > 30) / n) if n else float("nan")
        out["variants"][v] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--fig", default=None)
    ap.add_argument("--tex", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--ref", default=None, help="reference variant (default: base, else the first variant)")
    a = ap.parse_args()
    r = analyse(Path(a.run), a.ref)
    labels = {"base": "two-point 45 ms", "tp70": "two-point 70 ms", "q45": "quadratic 45 ms", "q70": "quadratic 70 ms",
              "tp45c": "two-point 45 ms + extrap.", "q70c": "quadratic 70 ms + extrap.", "echo": "echo (copy)",
              "tp45cg": "two-point 45 + extrap. 24 ms", "tp45cg4": "two-point 45 + extrap. 32 ms",
              "q70cg": "quadratic 70 + extrap. 24 ms", "q90": "quadratic 90 ms",
              "q90cg": "quadratic 90 + extrap. 24 ms", "q110cg": "quadratic 110 + extrap. 24 ms",
              "q90c": "quadratic 90 + extrap. 16 ms", "tp90cg": "two-point 90 + extrap. 24 ms",
              "L85c": "learned 85 ms, re-queried", "L100c": "learned 100 ms, re-queried", "L85": "learned 85 ms"}
    print(f"== case {r['setting']}")
    print(f" variant (ref {r['ref']})     | error % | vs ref (mean +- sd, better rounds) | per round | <300 300-450 450-600 >600 | pk/s chg/s age")
    for v, x in r["variants"].items():
        print(f" {labels.get(v, v):26s} | {x['error']:6.2f}  | {x['diff_mean']:+6.2f} +- {x['diff_sd']:.2f} ({x['better_rounds']}/{x['n_rounds']})"
              f" | {x['rounds']} | {x['err_0']:5.2f} {x['err_300']:6.2f} {x['err_450']:6.2f} {x['err_600']:6.2f}"
              f" | {x['pk_s']:.0f} {x['changes_s']:.0f} {x['cmd_age_ms']:.0f}")
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1), encoding="utf-8")
    if a.fig:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        vs = [v for v in r["variants"] if v != "echo"]
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
        for k, v in enumerate(vs):
            ys = r["variants"][v]["rounds"]
            axs[0].scatter([k] * len(ys), ys, s=14, color="0.5", zorder=3)
            axs[0].bar(k, r["variants"][v]["error"], color="#2563eb" if v != r["ref"] else "#6b7280", alpha=0.8)
        axs[0].set_xticks(range(len(vs)), [labels[v] for v in vs], rotation=30, ha="right", fontsize=8)
        axs[0].set_ylabel("error % (bar: pooled; dots: rounds)")
        axs[0].set_title(f"Case {r['setting']}: lead variants (deterministic eval)", fontsize=9)
        bins = ["<300", "300-450", "450-600", ">600"]
        for k, v in enumerate(vs):
            axs[1].plot(bins, [r["variants"][v][f"err_{lo}"] for lo, _ in SPEED_BINS], "o-", label=labels[v])
        axs[1].set_ylabel("error %")
        axs[1].set_xlabel("green speed (px/s)")
        axs[1].set_title("Error by green speed", fontsize=9)
        axs[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(a.fig, dpi=130)
    if a.tex:
        L = [r"\begin{table}[H]\centering\scriptsize",
             r"\caption{Case " + r["setting"] + r": lead variants in interleaved 60\,s deterministic-eval blocks (5 rounds, "
             r"random order per round). Error \% pooled; paired difference to the reference variant, " + labels.get(r["ref"], r["ref"]) + r" (mean $\pm$ sd "
             r"over rounds, rounds better); error by green speed; packets/s, command changes/s and the median age of the "
             r"displayed command (backlog check).}",
             r"\label{tab:" + Path(a.tex).stem.replace("_table", "").replace("_", "") + "}",
             r"\begin{tabular}{lrrrrrrrrrr}\toprule",
             r"variant & error & vs ref & better & $<$300 & 300--450 & 450--600 & $>$600 & pk/s & chg/s & age ms\\\midrule"]
        for v, x in r["variants"].items():
            L.append(" & ".join([labels.get(v, v), f"{x['error']:.2f}",
                                 "--" if v == r["ref"] else f"{x['diff_mean']:+.2f} $\\pm$ {x['diff_sd']:.2f}",
                                 "--" if v == r["ref"] else f"{x['better_rounds']}/{x['n_rounds']}",
                                 *(f"{x[f'err_{lo}']:.2f}" if np.isfinite(x[f'err_{lo}']) else "--" for lo, _ in SPEED_BINS),
                                 f"{x['pk_s']:.0f}", f"{x['changes_s']:.0f}", f"{x['cmd_age_ms']:.0f}"]) + r"\\")
        L += [r"\bottomrule\end{tabular}\end{table}"]
        Path(a.tex).write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
