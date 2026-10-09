"""Builds the data files behind the report's pgfplots figures (reports/final/data/*.dat)."""
from __future__ import annotations

import csv
import glob
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from chase.online.learned_lead import LearnedLead, features  # noqa: E402
from chase.online.reward import tolerance_T  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"
DATA = ROOT / "data" / "online"
REP = ROOT / "reports"
SPEEDS, SIZES = (100, 200, 300, 400, 500), (10, 30, 50, 70, 100)


def write(name, header, rows):
    with open(OUT / name, "w") as f:
        f.write(" ".join(header) + "\n")
        for r in rows:
            f.write(" ".join(str(round(v, 4)) if isinstance(v, float) else str(v) for v in r) + "\n")


def cells(name):
    rows = json.loads((REP / f"{name}.json").read_text())
    out = {}
    for c in sorted(rows, key=lambda c: (c.get("anchor", False), c["i"])):
        k = (int(c["speed"]), int(round(c["size"])))
        if k not in out and c.get("err_eval") is not None:
            out[k] = float(c["err_eval"])
    return out


def load_run(run):
    d = DATA / run
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    ev = [json.loads(line) for line in open(d / "events.jsonl")]
    clk = next(e for e in ev if e["kind"] == "clock")
    ds = [x for x in sorted(glob.glob(str(d / "log" / "2*"))) if Path(x, "packets.parquet").exists()]
    p = {k: np.concatenate([np.asarray(pq.read_table(Path(x, "packets.parquet")).column(k)) for x in ds])
         for k in ("t_arrival_us", "gx", "gy", "ex", "ey")}
    return cfg, ev, clk, p


def tolerance_and_ratio():
    write("tol.dat", ["size"] + [f"s{s}" for s in SPEEDS],
          [[z] + [2 * tolerance_T(s, z) for s in SPEEDS] for z in range(10, 101, 5)])
    pace = {100: 205.0, 200: 104.0, 300: 70.0, 400: 58.0, 500: 51.0}
    rows = []
    for s in SPEEDS:
        m = pace[s] * 0.1
        rows.append([s, pace[s], m] + [m / (2 * tolerance_T(s, z)) for z in (10, 50, 100)])
    write("ratio.dat", ["speed", "pace", "motion100", "r10", "r50", "r100"], rows)


def heatmaps():
    full = cells("sweep_full")
    sp_full = sorted({k[0] for k in full})
    sz_full = sorted({k[1] for k in full})
    with open(OUT / "heat_full.dat", "w") as f:
        f.write("x y z\n")
        for i, s in enumerate(sp_full):
            for j, z in enumerate(sz_full):
                f.write(f"{j} {i} {np.log10(max(full.get((s, z), 100.0), 0.01)):.3f}\n")
            f.write("\n")
    for name, run in (("heat_sched", "sweep_coarse_sched"), ("heat_b7", "sweep_coarse_blind7"),
                      ("heat_b3", "sweep_coarse_blind3")):
        c = cells(run)
        with open(OUT / f"{name}.dat", "w") as f:
            f.write("x y z\n")
            for i, s in enumerate(SPEEDS):
                for j, z in enumerate(SIZES):
                    f.write(f"{j} {i} {np.log10(max(c[(s, z)], 0.01)):.3f}\n")
                f.write("\n")


def blind_progression():
    reach = json.loads((REP / "reachable_cells.json").read_text())
    runs = [("B1", "sweep_coarse_blind"), ("B2", "sweep_coarse_blind2"), ("B3", "sweep_coarse_blind3"),
            ("B4", "sweep_coarse_blind4"), ("B5", "sweep_coarse_blind5"), ("B5b", "sweep_coarse_blind5s13"),
            ("B7", "sweep_coarse_blind7"), ("Inf", "sweep_coarse_sched"), ("Infb", "sweep_coarse_sched13")]
    rows = []
    for i, (lab, run) in enumerate(runs):
        c = cells(run)
        v = np.array([c[(s, z)] for s in SPEEDS for z in SIZES])
        low = np.mean([c[(s, z)] for s in SPEEDS[:4] for z in SIZES])
        r = reach.get(run)
        rr = np.mean([r[k][1] for k in r if not k.startswith("500")]) if r else low
        rows.append([i, lab, float(v.mean()), float(low), float(rr), int((v <= 1).sum())])
    write("blindprog.dat", ["i", "label", "mean25", "low", "lowreach", "le1"], rows)
    for s in SPEEDS:
        sel = {n: cells(n) for n in ("sweep_coarse_blind3", "sweep_coarse_blind5", "sweep_coarse_blind7",
                                     "sweep_coarse_sched")}
        write(f"lines_s{s}.dat", ["size", "b3", "b5", "b7", "inf"],
              [[z] + [max(sel[n][(s, z)], 0.02) for n in sel] for z in SIZES])


def cases():
    rows = []
    for i, (lab, f, best) in enumerate((("100/10", "cs_100_10", "tp45c"), ("150/10", "cs_150_10", "tp45c"),
                                        ("100/20", "cs_100_20", "tp45cg"), ("500/30", "cs_500_30", "q70cg"))):
        r = json.loads((REP / f"{f}.json").read_text())["variants"]
        rows.append([i, lab, r["echo"]["error"], r["base"]["error"], r[best]["error"]])
    write("cases.dat", ["i", "label", "echo", "base", "best"], rows)


def flagfit():
    r = json.loads((REP / "flagfit_informed.json").read_text())
    write("flagfit.dat", ["speed", "ratio", "lo", "hi", "c"],
          [[int(s), v["W_ratio"], v["W_ratio"] - v["W_p10"], v["W_p90"] - v["W_ratio"], v["c_med"]] for s, v in r.items()])


def seeds():
    r = json.loads((REP / "seeds_partial.json").read_text())
    rows = []
    for g, x in (("informed", 0), ("blind", 1)):
        for run, ps in zip(r[g]["runs"], r[g]["clean"]["per_seed"]):
            rows.append([x, run.rsplit("_s", 1)[1], ps["mean_no510"], ps["speeds100_400"], ps["speed500_30_100"]])
    write("seeds.dat", ["x", "seed", "mean", "low", "s500"], rows)


def predictors():
    cfg, _ev, clk, p = load_run("rep_inf_s23")
    ts_all = (p["t_arrival_us"] - clk["perf_us"]) / 1e6 + clk["sched_s"]
    ph = cfg["sweep"]["phases_s"]
    ll = LearnedLead(ROOT / "models" / "learned_lead_500.npz", online=False)
    H, K = 80.0, ll.k
    res = {}
    seen = set()
    for cell in cfg["sweep"]["cells"]:
        key = (cell["speed"], int(cell["size"]))
        if cell["speed"] != 500 or key in seen or key[1] == 100:
            continue
        seen.add(key)
        m = (ts_all >= cell["t0"] + ph["settle"]) & (ts_all < cell["t0"] + sum(ph.values()))
        t = p["t_arrival_us"][m].astype(float) / 1000.0
        g = np.stack([p["gx"][m], p["gy"][m]], 1).astype(float)
        new = np.r_[True, np.any(g[1:] != g[:-1], 1)]
        ts, gs = t[new], g[new]
        err = {"echo": [], "two": [], "quad": [], "learned": []}
        for i in range(0, len(t), 2):
            k = np.searchsorted(ts, t[i], side="right") - 1
            if k < K or t[i] + H > ts[-1] or t[i] - ts[k - K + 1] > 900.0:
                continue
            j = np.searchsorted(ts, t[i] + H, side="right")
            if j >= len(ts) or ts[j] - ts[j - 1] > 200.0:
                continue
            target = np.array([np.interp(t[i] + H, ts, gs[:, a]) for a in (0, 1)]) - gs[k]
            f = features(ts[: k + 1], gs[: k + 1], t[i], H, K)
            if np.abs(target - f[-2:]).max() > 25.0:
                continue
            v = (gs[k] - gs[k - 1]) / max(ts[k] - ts[k - 1], 1e-3)
            err["echo"].append(np.abs(target))
            err["two"].append(np.abs(gs[k] + v * (t[i] + H - ts[k]) - gs[k] - target))
            err["quad"].append(np.abs(f[-2:] - target))
            err["learned"].append(np.abs(f[-2:] + ll._mlp(f) - target))
        tt = 2 * tolerance_T(*key)
        res[key[1]] = {n: 100 * float((np.array(e) < tt).all(1).mean()) for n, e in err.items()}
        res[key[1]].update({f"p90_{n}": float(np.percentile(np.array(e).max(1), 90)) for n, e in err.items()})
    write("pred500.dat", ["size", "echo", "two", "quad", "learned", "p90echo", "p90two", "p90quad", "p90learned"],
          [[z, r["echo"], r["two"], r["quad"], r["learned"], r["p90_echo"], r["p90_two"], r["p90_quad"],
            r["p90_learned"]] for z, r in sorted(res.items())])


def snapshot_timing():
    _cfg, _ev, _clk, p = load_run("rep_inf_s21")
    t = p["t_arrival_us"].astype(float) / 1000.0
    g = np.stack([p["gx"], p["gy"]], 1)
    new = np.r_[True, np.any(g[1:] != g[:-1], 1)]
    d = np.diff(t[new])
    d = d[(d > 0) & (d < 100)]
    h, e = np.histogram(d, bins=np.arange(20, 92, 4))
    write("snapint.dat", ["ms", "share"], [[float(e[i] + 2), 100 * h[i] / len(d)] for i in range(len(h))])


def adaptation():
    rows = []
    for run, lab in (("sweep_coarse_blind3", "b3"), ("sweep_coarse_blind7", "b7"), ("sweep_coarse_sched", "inf")):
        cfg, _ev, clk, p = load_run(run)
        ts = (p["t_arrival_us"] - clk["perf_us"]) / 1e6 + clk["sched_s"]
        hit = ~(p["ex"].astype(bool) | p["ey"].astype(bool))
        cell = next(c for c in cfg["sweep"]["cells"] if (c["speed"], int(c["size"])) == (100, 10))
        series = []
        for b in np.arange(0, 120, 2):
            m = (ts >= cell["t0"] + b) & (ts < cell["t0"] + b + 2)
            series.append(100 * float(hit[m].mean()) if m.sum() > 20 else float("nan"))
        rows.append((lab, series))
    write("adapt_100_10.dat", ["t"] + [r[0] for r in rows],
          [[float(b + 1)] + [r[1][i] for r in rows] for i, b in enumerate(np.arange(0, 120, 2))])


def echo_prior():
    out = []
    for run in ("exp6_lownoise", "exp7_prior"):
        rows = list(csv.DictReader(open(DATA / run / "metrics.csv")))
        t0 = datetime.fromisoformat(rows[0]["wall"])
        out.append([((datetime.fromisoformat(r["wall"]) - t0).total_seconds() / 60, float(r["hit_pct"]),
                     float(r["a_std_x"])) for r in rows if int(r["packets"]) > 100])
    for name, rows in zip(("exp6", "exp7"), out):
        write(f"{name}.dat", ["min", "hit", "astd"], [r for r in rows if r[0] <= 15])


def policy_vs_echo():
    rows = json.loads((REP / "sweep_full.json").read_text())
    seen, out = set(), []
    for c in sorted(rows, key=lambda c: (c.get("anchor", False), c["i"])):
        k = (int(c["speed"]), int(round(c["size"])))
        if k in seen or c.get("err_echo") is None:
            continue
        seen.add(k)
        out.append([k[0], k[1], max(c["err_echo"], 0.01), max(c["err_eval"], 0.01), 1 if k[0] == 500 else 0])
    write("pve.dat", ["speed", "size", "echo", "policy", "s500"], out)
    e, pol = np.array([r[2] for r in out]), np.array([r[3] for r in out])
    print("policy better", int((pol < e).sum()), "of", len(out), "median echo", np.median(e), "median policy", np.median(pol))


def stall():
    rows = list(csv.DictReader(open(DATA / "rep_blind_s22" / "metrics.csv")))
    t0 = datetime.fromisoformat("2026-09-30T16:56:00")
    write("stall.dat", ["min", "pks", "applied", "hit"],
          [[(datetime.fromisoformat(r["wall"]) - t0).total_seconds() / 60, float(r["packets_per_s"]),
            float(r["applied_pct"]), float(r["hit_pct"])] for r in rows
           if int(r["packets"]) > 50 and 0 <= (datetime.fromisoformat(r["wall"]) - t0).total_seconds() <= 2400])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (tolerance_and_ratio, heatmaps, blind_progression, cases, flagfit, seeds, snapshot_timing,
               adaptation, echo_prior, stall, policy_vs_echo, predictors):
        fn()
        print("done", fn.__name__)
