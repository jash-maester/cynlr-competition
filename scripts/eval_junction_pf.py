"""Evaluate the deployable junction particle filter (``jpf``) against lead / hedge / jpf_oracle_timing.

Every run goes through ``chase.classical.eval_grid.run_cell`` (5.5 ms command clock, in-flight guard 1: the
controller's own count for lead / jpf — they share lead's ``DelayEstimator`` — and the client-side ``AckGuard``
for hedge), so the numbers are comparable to reports/classical.md.  Two things are patched *inside the worker
process only*: the recording twin is subclassed to also log every path's first-tick time and start point (and to
serve the ground truth to ``jpf_oracle_timing`` through ``junction_pf.set_oracle``), and the registry ``make`` is
wrapped to keep the controller instance (its junction log and compute timings).  Nothing else changes.

Per (profile, cell) there are ``--episodes`` twin episodes of ``--paths`` + 1 paths each (seed
``--seed + 100·cell + episode``); the cold-start path 0 of every episode is dropped, so every statistic covers
``episodes × paths`` junction paths, paired across methods (the paths are identical: they come from the twin's
path RNG).  Reported: Error % mean / p95 / pass (< 1 %) with percentile-bootstrap CIs, the paired mean
difference vs lead, misses per junction in the first 40 ticks of each path, the junction-time and p0 estimation
errors of jpf (prior at window entry and posterior at hand-back), window counts and per-command compute.

  nice -n 10 .venv/bin/python scripts/eval_junction_pf.py --workers 2                 # full evaluation
  nice -n 10 .venv/bin/python scripts/eval_junction_pf.py --seed 1000 --paths 12 --episodes 2 \
      --methods lead,jpf --profiles nominal --kw '{"margin_sigma": 2.5}' --tag dev    # tuning (seeds < 100000)
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CELLS = [(200, 50.0), (100, 10.0), (300, 25.0), (500, 100.0)]
METHODS = ["lead", "hedge", "jpf", "jpf_oracle_timing"]
WIN = 40


# ============================================================================================ worker side
def _install():
    """Patch eval_grid inside this process: truth-logging twin + controller capture (see module doc)."""
    from chase.classical import eval_grid, junction_pf
    from chase.sim import path as simpath
    from chase.sim.core import MS

    if getattr(eval_grid, "_jpf_patched", False):
        return
    base_twin = eval_grid._RecordingTwin
    base_make = eval_grid.make

    class TruthTwin(base_twin):
        current = None

        def _alloc(self) -> None:
            super()._alloc()
            self.path_start: dict[int, float] = {}  # pid -> time of its first drawn tick (ms)
            self.path_p0: dict[int, tuple[int, int]] = {}
            TruthTwin.current = self
            junction_pf.set_oracle(self)

        def _new_path(self, b: int, first: bool = False) -> None:
            self.path_p0[int(self.path_id[b])] = (int(self.last_pos[b, 0]), int(self.last_pos[b, 1]))
            super()._new_path(b, first)

        def _ui_tick(self, e) -> None:
            pid0, tk0, t_tick = int(self.path_id[0]), int(self.ticks[0]), int(self.t_ui[0])
            super()._ui_tick(e)
            if int(self.path_id[0]) == pid0 and tk0 == 0 and int(self.ticks[0]) == 1:
                self.path_start[pid0] = t_tick / MS

        def junction_info(self, t_ms: float) -> dict:
            P = float(self.tp["ui_tick"][0])
            jx = int(self.tp["junction_extra_ticks"][0])
            strict = bool(self.tp["end_test_strict"][0])
            pid, ticks = int(self.path_id[0]), int(self.ticks[0])
            t_next = int(self.t_ui[0]) / MS
            last = int(self.plen[0]) - 1
            t0_cur = self.path_start.get(pid, t_next if ticks == 0 else float("nan"))
            if ticks == 0:  # end tick / pause: the current path has not drawn yet — that is the junction
                return {"pid": pid - 1, "ticks": -1, "t0_cur": t0_cur, "next_pid": pid, "t0_next": t_next,
                        "p0_next": self.path_p0.get(pid, (0, 0)), "T": P, "jx": jx}
            r = (last - int(self.idx[0]) + 1) if strict else (last - int(self.idx[0]))
            li = last if strict else last - 1
            p = simpath.round_half_even(self.paths[0, li])
            p = np.minimum(np.maximum(p, self.box_lo[0]), self.box_hi[0])
            return {"pid": pid, "ticks": ticks, "t0_cur": t0_cur, "next_pid": pid + 1,
                    "t0_next": t_next + (max(r, 0) + jx) * P, "p0_next": (int(p[0]), int(p[1])), "T": P,
                    "jx": jx}

    def capture_make(*a, **kw):
        ctrl = base_make(*a, **kw)
        capture_make.last = ctrl
        return ctrl

    eval_grid._RecordingTwin = TruthTwin
    eval_grid.make = capture_make
    eval_grid._jpf_patched = True
    eval_grid._truth_twin = TruthTwin
    eval_grid._capture = capture_make


def _job(args: tuple) -> dict:
    name, profile, speed, size, n_paths, seed, kw = args
    _install()
    from chase.classical import eval_grid

    t0 = time.perf_counter()
    res = eval_grid.run_cell(name, profile, speed, size, n_paths=n_paths + 1, seed=seed, command_clock_ms=5.5,
                             max_inflight=1, tuned=True, ctrl_kw=kw)
    tw = eval_grid._truth_twin.current
    ctrl = eval_grid._capture.last
    rows = np.array(tw.tick_rows, eval_grid.TICK_DTYPE)
    errs = np.asarray(res.errors, float)
    pids = np.arange(errs.size)
    keep = pids >= 1
    miss40, pre20 = [], []
    for pid in pids[keep]:
        r = rows[(rows["path_id"] == pid) & (rows["tick"] <= WIN)]
        miss40.append(int(r["flag"].sum()))
        q = rows[rows["path_id"] == pid - 1]
        pre20.append(int(q["flag"][-20:].sum()))
    out = {"name": name, "profile": profile, "speed": speed, "size": size, "seed": seed,
           "errors": errs[keep].tolist(), "miss40": miss40, "pre20": pre20, "seconds": time.perf_counter() - t0,
           "d_true_ms": res.d_true_ms, "n_skipped": res.n_skipped}
    jl = getattr(ctrl, "junction_log", None)
    if jl is not None:
        starts = np.array(sorted(tw.path_start.items()))  # (pid, t_ms)
        est = []
        for rec in jl:
            if starts.size == 0:
                break
            i = int(np.argmin(np.abs(starts[:, 1] - rec["t0_post"])))
            pid, t_true = int(starts[i, 0]), float(starts[i, 1])
            p0_true = np.asarray(tw.path_p0.get(pid, (np.nan, np.nan)), float)
            est.append({"pid": pid, "mode": rec["mode"], "T": rec["T"],
                        "t0_prior_err": rec["t0_pred"] - t_true if rec["mode"] == "pred" else float("nan"),
                        "t0_post_err": rec["t0_post"] - t_true, "sigma": rec["sigma"],
                        "p0_prior_err": float(np.hypot(*(np.asarray(rec["p0_pred"]) - p0_true))),
                        "p0_post_err": float(np.hypot(*(np.asarray(rec["p0_post"]) - p0_true))),
                        "n_new_snap": rec["n_new_snap"], "n_flag": rec["n_flag"],
                        "win_ticks": (rec["t_exit"] - rec["t_enter"]) / rec["T"]})
        cm = np.asarray(ctrl.cmd_ms, float)
        wm = np.asarray(ctrl.win_cmd_ms, float)
        om = np.asarray(ctrl.obs_ms, float)
        out.update({"est": est, "n_windows": ctrl.n_windows, "n_fallback": ctrl.n_fallback, "n_late": ctrl.n_late,
                    "n_false_alarm": ctrl.n_false_alarm, "n_true_junctions": int(len(tw.path_start) - 1),
                    "cmd_ms": [float(np.percentile(cm, q)) for q in (50, 90, 99)] + [float(cm.mean())],
                    "win_cmd_ms": ([float(np.percentile(wm, q)) for q in (50, 90, 99)] + [float(wm.mean())])
                    if wm.size else [],
                    "obs_ms": [float(np.percentile(om, q)) for q in (50, 90, 99)] + [float(om.mean())]})
    return out


# ============================================================================================ statistics
def _boot(x, fn=np.mean, n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n, x.size))
    b = np.array([fn(x[i]) for i in idx]) if fn is not np.mean else x[idx].mean(axis=1)
    return float(fn(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def _p95(x):
    return np.percentile(x, 95)


def _pass(x):
    return 100.0 * np.mean(np.asarray(x) < 1.0)


def summarise(results: list[dict]) -> dict:
    groups: dict[tuple, dict[str, list[dict]]] = {}
    for r in results:
        groups.setdefault((r["profile"], r["speed"], r["size"]), {}).setdefault(r["name"], []).append(r)
    out = {}
    for key, by in groups.items():
        cell = {}
        for name, rs in by.items():
            rs = sorted(rs, key=lambda r: r["seed"])
            e = np.concatenate([r["errors"] for r in rs])
            m = np.concatenate([r["miss40"] for r in rs]).astype(float)
            pre = np.concatenate([r["pre20"] for r in rs]).astype(float)
            s = {"n": int(e.size), "mean": _boot(e), "p95": _boot(e, _p95, 1000), "pass": _boot(e, _pass, 1000),
                 "miss40": _boot(m), "pre20": float(pre.mean()), "errors": e.tolist(), "miss40_raw": m.tolist(),
                 "seconds": float(sum(r["seconds"] for r in rs))}
            if "est" in rs[0]:
                est = [x for r in rs for x in r["est"]]
                pred = [x for x in est if x["mode"] == "pred"]
                T = np.array([x["T"] for x in est]) if est else np.ones(1)

                def med(v):
                    v = np.abs(np.asarray(v, float))
                    v = v[np.isfinite(v)]
                    return (float(np.median(v)), float(np.percentile(v, 90))) if v.size else (float("nan"),) * 2

                s["est"] = {"n_windows": int(sum(r["n_windows"] for r in rs)),
                            "n_pred": len(pred), "n_fallback": int(sum(r["n_fallback"] for r in rs)),
                            "n_late": int(sum(r["n_late"] for r in rs)),
                            "n_false_alarm": int(sum(r["n_false_alarm"] for r in rs)),
                            "n_true": int(sum(r["n_true_junctions"] for r in rs)),
                            "t0_prior_ticks": med([x["t0_prior_err"] / x["T"] for x in pred]),
                            "t0_prior_bias_ticks": float(np.nanmean([x["t0_prior_err"] / x["T"] for x in pred]))
                            if pred else float("nan"),
                            "sigma_ticks": float(np.median([x["sigma"] / x["T"] for x in pred])) if pred else float("nan"),
                            "t0_post_ticks": med([x["t0_post_err"] / x["T"] for x in est]),
                            "p0_prior_px": med([x["p0_prior_err"] for x in est]),
                            "p0_post_px": med([x["p0_post_err"] for x in est]),
                            "win_ticks": float(np.median([x["win_ticks"] for x in est])) if est else float("nan"),
                            "n_new_snap": float(np.median([x["n_new_snap"] for x in est])) if est else float("nan"),
                            "n_flag": float(np.median([x["n_flag"] for x in est])) if est else float("nan"),
                            "T_med": float(np.median(T))}
                s["cmd_ms"] = np.median([r["cmd_ms"] for r in rs], axis=0).tolist()
                s["win_cmd_ms"] = np.median([r["win_cmd_ms"] for r in rs if r["win_cmd_ms"]], axis=0).tolist() \
                    if any(r["win_cmd_ms"] for r in rs) else []
                s["obs_ms"] = np.median([r["obs_ms"] for r in rs], axis=0).tolist()
            cell[name] = s
        if "lead" in cell:
            base_e = np.asarray(cell["lead"]["errors"])
            base_m = np.asarray(cell["lead"]["miss40_raw"])
            for name, s in cell.items():
                if name != "lead" and len(s["errors"]) == base_e.size:
                    s["d_mean"] = _boot(np.asarray(s["errors"]) - base_e)
                    s["d_miss40"] = _boot(np.asarray(s["miss40_raw"]) - base_m)
        out["|".join(str(k) for k in key)] = cell
    return out


def _ci(t, fmt="{:.2f}") -> str:
    return (fmt + " [" + fmt + ", " + fmt + "]").format(*t)


def markdown(summary: dict) -> str:
    lines = [("| profile | cell | method | Error % [CI] | Δ vs lead [CI] | p95 % | pass % [CI] | "
              "misses/junction ticks 0–39 [CI] | Δ misses | misses in the last 20 ticks before |"),
             "|---|---|---|---|---|---|---|---|---|---|"]
    for key, cell in summary.items():
        prof, sp, sz = key.split("|")
        for name in [m for m in METHODS if m in cell] + [m for m in cell if m not in METHODS]:
            s = cell[name]
            d = _ci(s["d_mean"]) if "d_mean" in s else "—"
            dm = _ci(s["d_miss40"]) if "d_miss40" in s else "—"
            lines.append(f"| {prof} | ({sp},{float(sz):g}) | {name} | {_ci(s['mean'])} | {d} | {s['p95'][0]:.2f} | "
                         f"{_ci(s['pass'], '{:.0f}')} | {_ci(s['miss40'])} | {dm} | {s['pre20']:.2f} |")
    lines += ["", ("| profile | cell | method | windows (pred/fallback/late/false) / true junctions | "
                   "t0 prior err ticks med/p90 (bias) | σ_t ticks | t0 post err ticks med/p90 | "
                   "p0 prior px med/p90 | p0 post px | win ticks | new snaps / flags | "
                   "cmd ms p50/p90/p99 (window p50) |"),
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, cell in summary.items():
        prof, sp, sz = key.split("|")
        for name, s in cell.items():
            if "est" not in s:
                continue
            e = s["est"]
            wc = s["win_cmd_ms"][0] if s["win_cmd_ms"] else float("nan")
            lines.append(
                f"| {prof} | ({sp},{float(sz):g}) | {name} | {e['n_windows']} ({e['n_pred']}/{e['n_fallback']}/"
                f"{e['n_late']}/{e['n_false_alarm']}) / {e['n_true']} | {e['t0_prior_ticks'][0]:.2f}/"
                f"{e['t0_prior_ticks'][1]:.2f} ({e['t0_prior_bias_ticks']:+.2f}) | {e['sigma_ticks']:.2f} | "
                f"{e['t0_post_ticks'][0]:.2f}/{e['t0_post_ticks'][1]:.2f} | {e['p0_prior_px'][0]:.1f}/"
                f"{e['p0_prior_px'][1]:.1f} | {e['p0_post_px'][0]:.1f} | {e['win_ticks']:.0f} | "
                f"{e['n_new_snap']:.0f} / {e['n_flag']:.0f} | {s['cmd_ms'][0]:.2f}/{s['cmd_ms'][1]:.2f}/"
                f"{s['cmd_ms'][2]:.2f} ({wc:.2f}) |")
    return "\n".join(lines) + "\n"


# ============================================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", default="nominal,harsh")
    ap.add_argument("--cells", default=",".join(f"{s}x{z:g}" for s, z in CELLS))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--paths", type=int, default=24, help="junction paths per episode (+1 cold start)")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--seed", type=int, default=100_000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--kw", default="{}", help="JSON knobs for jpf and jpf_oracle_timing")
    ap.add_argument("--tag", default="eval")
    ap.add_argument("--out", default=str(REPO / "runs" / "junction_pf"))
    a = ap.parse_args()
    kw = json.loads(a.kw)
    cells = [(int(c.split("x")[0]), float(c.split("x")[1])) for c in a.cells.split(",")]
    all_cells = {c: i for i, c in enumerate(CELLS)}
    jobs = []
    for prof in a.profiles.split(","):
        for cell in cells:
            ci = all_cells.get(cell, len(all_cells))
            for ep in range(a.episodes):
                for name in a.methods.split(","):
                    k = kw if name.startswith("jpf") else {}
                    jobs.append((name, prof, cell[0], cell[1], a.paths, a.seed + 100 * ci + ep, k))
    jobs.sort(key=lambda j: -j[2] * (3 if j[0] == "hedge" else 1))  # long jobs first
    t0 = time.perf_counter()
    if a.workers <= 1:
        results = [_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            results = list(ex.map(_job, jobs, chunksize=1))
    summary = summarise(results)
    md = markdown(summary)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"args": vars(a), "seconds": time.perf_counter() - t0}
    (out / f"{a.tag}.json").write_text(json.dumps({"meta": meta, "summary": summary, "runs": results},
                                                  default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    (out / f"{a.tag}.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"{len(jobs)} runs in {meta['seconds']:.0f} s -> {out / a.tag}.json")


if __name__ == "__main__":
    main()

