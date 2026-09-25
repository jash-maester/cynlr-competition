"""Anatomy of the post-junction blind window and the information-limited bound (reports/active_sensing.md).

All functions take a :class:`chase.analysis.study.StudyResult` (the twin's per-tick ground truth and the packet
log with the source of every snapshot / flag).  Junction j = the start of path ``pid ≥ 1`` (path 0 is the cold
start from (0, 0) and is excluded).  Relative tick r: r ≥ 0 is tick r of the new path, r < 0 the |r|-th last
tick of the previous path.
"""
from __future__ import annotations

import numpy as np

from chase.analysis.particles import JunctionPF, make_particles
from chase.sim.core import MS

__all__ = ["bootstrap_mean_ci", "first_snapshot", "info_bound", "junction_matrix", "relock_tick", "window_stats"]


def _paths(res) -> dict[int, np.ndarray]:
    t = res.ticks
    out = {}
    for pid in np.unique(t["pid"]):
        out[int(pid)] = t[t["pid"] == pid]
    return out


def junction_matrix(res, r_lo: int = -10, r_hi: int = 40, first_pid: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(pids (J,), flags (J, r_hi − r_lo) float with NaN where the tick does not exist)."""
    P = _paths(res)
    pids = [p for p in sorted(P) if p >= first_pid and p - 1 in P]
    R = r_hi - r_lo
    M = np.full((len(pids), R), np.nan)
    for i, p in enumerate(pids):
        cur, prev = P[p], P[p - 1]
        for j, r in enumerate(range(r_lo, r_hi)):
            if r >= 0:
                if r < cur.size:
                    M[i, j] = float(cur["flag"][r])
            elif -r <= prev.size:
                M[i, j] = float(prev["flag"][r])
    return np.asarray(pids), M


def window_stats(res, W: int = 20, pre: int = 10, first_pid: int = 1) -> dict:
    """Per-path misses inside [−pre, W) around the path's start vs all misses; Error % with and without them."""
    P = _paths(res)
    pids = [p for p in sorted(P) if p >= first_pid]
    tot, win, post, pre_m, n_ticks = [], [], [], [], []
    for p in pids:
        cur = P[p]
        f = cur["flag"]
        m_post = int(f[:W].sum())
        m_pre = int(P[p - 1]["flag"][-pre:].sum()) if (p - 1) in P and pre > 0 else 0
        tot.append(int(f.sum()))
        post.append(m_post)
        pre_m.append(m_pre)
        win.append(m_post)
        n_ticks.append(int(cur.size))
    tot = np.asarray(tot, float)
    post = np.asarray(post, float)
    pre_m = np.asarray(pre_m, float)
    n = np.asarray(n_ticks, float)
    return {"n_paths": len(pids), "misses_per_path": float(tot.mean()), "post_W_per_junction": float(post.mean()),
            "pre_per_junction": float(pre_m.mean()),
            "share_post_W": float(post.sum() / max(tot.sum(), 1)),
            "err_pct": float(np.mean(100 * tot / n)), "err_pct_post_W": float(np.mean(100 * post / n)),
            "err_pct_excl_post_W": float(np.mean(100 * (tot - post) / n)), "post": post, "tot": tot, "n": n}


def first_snapshot(res, first_pid: int = 1) -> dict:
    """Per junction: arrival time (ms after the new path's first tick) of the first packet whose stale snapshot
    shows the new path, the tick index it shows, and the same for the first flag of the new path."""
    P = _paths(res)
    pk = res.packets
    out = {"pid": [], "snap_ms": [], "snap_k": [], "flag_ms": []}
    for p in sorted(P):
        if p < first_pid or p - 1 not in P:
            continue
        t0 = float(P[p]["t_us"][0])
        s = pk[pk["snap_pid"] == p]
        f = pk[pk["flag_pid"] == p]
        if s.size == 0:
            continue
        out["pid"].append(p)
        out["snap_ms"].append((float(s["t_us"][0]) - t0) / MS)
        out["snap_k"].append(int(s["snap_k"][0]))
        out["flag_ms"].append((float(f["t_us"][0]) - t0) / MS if f.size else np.nan)
    return {k: np.asarray(v, float) for k, v in out.items()}


def relock_tick(row: np.ndarray, run: int = 10) -> float:
    """First r ≥ 0 of a junction-matrix row (from r = 0) after which ``run`` consecutive ticks are inside."""
    x = np.nan_to_num(row, nan=0.0)
    for r in range(x.size - run + 1):
        if not x[r:r + run].any():
            return float(r)
    return float("nan")


def bootstrap_mean_ci(x, n_boot: int = 4000, seed: int = 0, paired_with=None) -> tuple[float, float, float]:
    """(mean, lo, hi) percentile-bootstrap 95 % CI of mean(x) or of mean(x − paired_with)."""
    x = np.asarray(x, float)
    if paired_with is not None:
        x = x - np.asarray(paired_with, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    m = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def info_bound(res, table, S: int = 4096, Kb: int = 40, delta_ms: float = 0.5, first_pid: int = 1,
               variants=("prior", "snap", "fresh"), seed: int = 11, kappa: float = 1.0,
               max_junctions: int | None = None) -> dict:
    """Information-limited post-junction misses (see reports/active_sensing.md §1).

    For every junction and every tick k < Kb the Bayes-optimal target under the information that has reached the
    client by ``t_k − delta_ms`` is chosen (max posterior P(inside at tick k)) and scored against the true green:

    * ``prior``: no information after the junction (p0, N, the tick schedule only);
    * ``snap``:  + every stale snapshot of the new path that has arrived — the snapshot-only bound.  Snapshot
      information does not depend on the commands, so a per-tick Bayes decision is optimal and the realised
      misses are the (MC-approximated) information limit of any controller that ignores the flags;
    * ``fresh``: + the exact green of every tick whose flags have arrived — a ceiling for anything the fresh
      flag channel could deliver (a flag pair is a 2-bit function of that green).

    Returns ``{variant: {"miss": (J, Kb) bool, "p_in": (J, Kb)}, "pids": (J,)}``."""
    P = _paths(res)
    pk = res.packets
    pids = [p for p in sorted(P) if p >= first_pid and p - 1 in P and P[p].size >= Kb]
    if max_junctions is not None:
        pids = pids[:max_junctions]
    tw_lo, tw_hi = res.box
    out = {v: {"miss": np.zeros((len(pids), Kb), bool), "p_in": np.zeros((len(pids), Kb))} for v in variants}
    for i, p in enumerate(pids):
        cur = P[p]
        g = np.stack([cur["gx"][:Kb], cur["gy"][:Kb]], axis=1).astype(np.int64)
        tk = cur["t_us"][:Kb].astype(float)
        p0 = res.path_info[p]["p0"]
        rng = np.random.default_rng([seed, p])
        _seeds, pts = make_particles(rng, p0, table, S, res.pane[0], res.pane[1])
        s = pk[(pk["snap_pid"] == p) & (pk["snap_k"] >= 0)]
        _u, first = np.unique(s["snap_k"], return_index=True)
        snaps = s[np.sort(first)]
        f = pk[(pk["flag_pid"] == p) & (pk["flag_k"] >= 0)]
        _u, first = np.unique(f["flag_k"], return_index=True)
        flags = f[np.sort(first)]
        for v in variants:
            pf = JunctionPF(pts, res.sg, res.two_t / 2.0, res.strict, seeds=None, kappa=kappa, cmd_lo=tw_lo,
                            cmd_hi=tw_hi)
            events = []
            if v in ("snap", "fresh"):
                events += [(float(r["t_us"]), 0, int(r["snap_k"]), (int(r["gx"]), int(r["gy"]))) for r in snaps]
            if v == "fresh":
                all_g = np.stack([cur["gx"], cur["gy"]], axis=1)
                events += [(float(r["t_us"]), 1, int(r["flag_k"]), tuple(int(a) for a in all_g[int(r["flag_k"])]))
                           for r in flags if int(r["flag_k"]) < cur.size]
            events.sort(key=lambda e: (e[0], e[1]))
            e_i = 0
            for k in range(Kb):
                t_dec = tk[k] - delta_ms * MS
                while e_i < len(events) and events[e_i][0] <= t_dec:
                    _t, _kind, kk, gg = events[e_i]
                    pf.condition_snapshot(kk, gg)
                    e_i += 1
                c, info = pf.choose([(k, 1.0)])
                out[v]["p_in"][i, k] = info["p_in"]
                out[v]["miss"][i, k] = bool(np.any(np.abs(g[k] - c) > pf.lim))
    out["pids"] = np.asarray(pids)
    return out
