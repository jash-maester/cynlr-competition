"""Blind-window / active-sensing study harness (reports/active_sensing.md).

* :class:`StudyTwin` — a B = 1 :class:`~chase.sim.core.VecTwin` that records every scored tick, every delivered
  packet together with the *source* of its contents (which path / tick the stale snapshot shows, which path /
  tick / scored blue the fresh flags belong to), and every path's start point and true seeds.  ``chase/sim`` is
  untouched: the event handlers are wrapped (``_new_path`` is re-implemented with ``generate_path_full`` so the
  seeds are visible; the RNG stream is identical).
* :class:`JunctionController` — ``lead`` everywhere except the first ``window`` ticks of every new path, where a
  junction policy chooses the command: ``hold`` (previous end point), ``prior`` (Bayes hedge under the seed prior,
  no updates), ``passive`` (snapshot-only posterior), ``greedy`` (snapshot + flag posterior), ``infogain``
  (greedy + λ · mutual information of the next flag pair) or ``oracle`` (true green).  The junction policies are
  given the *junction-oracle* information a timing-locked client would have — the previous end point p0, N,
  the tick schedule, and which tick / blue each packet's flags and snapshot belong to — but nothing about the
  new path's seeds; ``lead`` gets none of it.
* :func:`run_study` — the packet loop (5.5 ms command clock, in-flight guard 1, as ``eval_grid.run_cell``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from chase.analysis.particles import JunctionPF, SplineTable, inside_limit, make_particles
from chase.classical.base import ControllerConfig
from chase.classical.registry import make
from chase.sim import path
from chase.sim.core import KIND_P, MS, VecTwin, load_spec
from chase.sim.timing import load_profiles

__all__ = ["POLICIES", "JunctionController", "StudyResult", "StudyTwin", "get_table", "run_study"]

REPO = Path(__file__).resolve().parents[2]
POLICIES = ("lead", "hold", "prior", "passive", "greedy", "infogain", "voi", "oracle")
PF_POLICIES = ("prior", "passive", "greedy", "infogain", "voi")

TICK_DTYPE = np.dtype([("pid", np.int64), ("k", np.int64), ("t_us", np.int64), ("gx", np.int32), ("gy", np.int32),
                       ("bx", np.int32), ("by", np.int32), ("flag", np.bool_)])
PKT_DTYPE = np.dtype([("t_us", np.int64), ("snap_pid", np.int64), ("snap_k", np.int64), ("gx", np.int32),
                      ("gy", np.int32), ("flag_pid", np.int64), ("flag_k", np.int64), ("bx", np.int32),
                      ("by", np.int32), ("ex", np.bool_), ("ey", np.bool_)])

_TABLES: dict[tuple[int, int], SplineTable] = {}


def get_table(n: int, K: int = 48) -> SplineTable:
    """Process-wide cache of :class:`SplineTable` per (N, K)."""
    key = (int(n), int(K))
    if key not in _TABLES:
        _TABLES[key] = SplineTable(int(n), K=int(K), grid=128)
    return _TABLES[key]


# ============================================================================================ twin
class StudyTwin(VecTwin):
    """B = 1 recording twin (see the module docstring).  Testing mode only."""

    def _alloc(self) -> None:
        super()._alloc()
        self.tick_rows: list[tuple] = []
        self.path_done: list[tuple[int, float, int]] = []
        self.path_info: dict[int, dict] = {}
        self.last_src = (-1, -1)  # (pid, k) of the green on screen
        self.snap_src = [(-1, -1), (-1, -1)]  # sources of snap_cur, snap_prev
        self.flag_src = (-1, -1, 0, 0)  # (pid, k, bx, by) of the last scored tick
        self.pq_meta = np.full((self.PQ, 6), -1, np.int64)
        self.pkt_rows: list[tuple] = []
        self.last_meta: tuple = (-1, -1, -1, -1, 0, 0)

    def _new_path(self, b: int, first: bool = False) -> None:
        if self.learning[b]:
            raise ValueError("StudyTwin supports testing mode only")
        n = int(self.n_next[b])
        self.n[b] = n
        last = (int(self.last_pos[b, 0]), int(self.last_pos[b, 1]))
        gp = path.generate_path_full(self.path_rngs[b], last, n, self.path_params[b])
        pth = np.asarray(gp.path, np.float64)
        L = pth.shape[0]
        if L > self.paths.shape[1]:
            self.paths = np.pad(self.paths, ((0, 0), (0, L - self.paths.shape[1]), (0, 0)))
        self.paths[b, :L] = pth
        self.plen[b] = L
        self.idx[b] = 1
        self.fwd[b] = True
        self.path_info[int(self.path_id[b])] = {"p0": last, "seeds": np.asarray(gp.seeds).tolist(), "n": n}

    def _ui_tick(self, e) -> None:
        pid0 = int(self.path_id[0])
        err0, tk0 = int(self.err_cnt[0]), int(self.ticks[0])
        t_tick = int(self.t_ui[0])
        super()._ui_tick(e)
        if int(self.path_id[0]) != pid0:
            self.path_done.append((pid0, 100.0 * err0 / max(tk0, 1), tk0))
        elif int(self.ticks[0]) > tk0:
            k = int(self.ticks[0]) - 1
            g, bl = self.green_pos[0], self.blue_pos[0]
            self.tick_rows.append((pid0, k, t_tick, int(g[0]), int(g[1]), int(bl[0]), int(bl[1]),
                                   bool(self.ex[0] | self.ey[0])))
            self.last_src = (pid0, k)
            self.flag_src = (pid0, k, int(bl[0]), int(bl[1]))

    def _tx_step(self, e) -> None:
        t_last = int(self.t_snap_last[0])
        c0, h0 = int(self.pq_count[0]), int(self.pq_head[0])
        super()._tx_step(e)
        if int(self.t_snap_last[0]) != t_last:  # refresh: snap_prev <- snap_cur <- the green on screen
            self.snap_src = [self.last_src, self.snap_src[0]]
        meta = (*self.snap_src[1], *self.flag_src)
        for i in range(int(self.pq_count[0]) - c0):
            self.pq_meta[(h0 + c0 + i) % self.PQ] = meta

    def next_packet(self):
        pkt = super().next_packet()
        slot = (int(self.pq_head[0]) - 1) % self.PQ
        m = tuple(int(v) for v in self.pq_meta[slot])
        self.last_meta = m
        self.pkt_rows.append((int(pkt.t_us[0]), m[0], m[1], int(pkt.gx[0]), int(pkt.gy[0]), m[2], m[3], m[4], m[5],
                              bool(pkt.ex[0]), bool(pkt.ey[0])))
        return pkt

    # -- junction-oracle information (the previous path and the tick schedule; never the new seeds) ----------
    def _last_drawn_idx(self) -> int:
        return int(self.plen[0]) - 1 if bool(self.tp["end_test_strict"][0]) else int(self.plen[0]) - 2

    def p0_of(self, pid: int) -> tuple[int, int]:
        """Start point (seed 0) of path ``pid`` = the last drawn green of path pid − 1."""
        if pid in self.path_info:
            return tuple(self.path_info[pid]["p0"])
        if pid != int(self.path_id[0]) + 1:
            raise KeyError(pid)
        p = path.round_half_even(self.paths[0, self._last_drawn_idx()])
        p = np.minimum(np.maximum(p, self.box_lo[0]), self.box_hi[0])
        return int(p[0]), int(p[1])

    def n_of(self, pid: int) -> int:
        return int(self.path_info[pid]["n"]) if pid in self.path_info else int(self.n_next[0])

    def scored_ticks(self, t_from: float, t_to: float, max_n: int = 8) -> list[tuple[int, int, float]]:
        """(pid, k, t_us) of the scored ticks in [t_from, t_to) from the scheduled next tick and the nominal
        period (later jitter / stalls unknown), crossing into the next path with the junction pause."""
        P = float(self.tp["ui_tick"][0]) * MS
        extra = int(self.tp["junction_extra_ticks"][0])
        strict_end = bool(self.tp["end_test_strict"][0])
        t = float(self.t_ui[0])
        pid, idx, plen, k = int(self.path_id[0]), int(self.idx[0]), int(self.plen[0]), int(self.ticks[0])
        out: list[tuple[int, int, float]] = []
        for _ in range(10_000):
            if t >= t_to or len(out) >= max_n:
                break
            last = plen - 1
            if (idx > last) if strict_end else (idx >= last):
                pid, idx, k = pid + 1, 1, 0
                plen = 3 * int(self.n_next[0]) - 1
                t += extra * P
                continue
            if t >= t_from:
                out.append((pid, k, t))
            idx, k, t = idx + 1, k + 1, t + P
        return out

    def true_green(self, pid: int, k: int):
        """Drawn green of tick k of the CURRENT path (oracle only); None for another path."""
        if pid != int(self.path_id[0]) or 1 + k >= int(self.plen[0]):
            return None
        p = path.round_half_even(self.paths[0, 1 + k])
        return np.minimum(np.maximum(p, self.box_lo[0]), self.box_hi[0]).astype(np.int64)


# ============================================================================================ controller
class JunctionController:
    """``lead`` + a junction policy for the first ``window`` ticks of every new path (module docstring)."""

    def __init__(self, base, twin: StudyTwin, policy: str = "greedy", window: int = 20, S: int = 2048, K: int = 48,
                 lam: float = 0.0, kappa: float = 1.0, eps: float = 0.01, seed: int = 0, clock_ms: float = 5.5,
                 apply_lag_ms: float = 0.1, record_pids=(), first_pid: int = 1, gamma: float = 1.0,
                 lookahead: int = 2) -> None:
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        self.base, self.tw, self.policy = base, twin, policy
        self.name = f"junction:{policy}"
        self.window, self.S, self.K = int(window), int(S), int(K)
        self.lam, self.kappa, self.eps, self.seed = float(lam), float(kappa), float(eps), int(seed)
        self.clock_us, self.lag_us = clock_ms * MS, apply_lag_ms * MS
        self.record_pids = {int(p) for p in record_pids}
        self.first_pid = int(first_pid)
        self.gamma, self.lookahead = float(gamma), int(lookahead)
        self.pfs: dict[int, JunctionPF] = {}
        self.decisions: list[tuple] = []  # (pid, k, t_us, cx, cy, p_in, ess, sd, entropy, n_snap, n_flag, ms)
        self.bank_ms: list[float] = []
        self.obs_ms: list[float] = []
        self.base_ms: list[float] = []
        self.traces: dict[int, list[dict]] = {}
        self.delay = getattr(base, "delay", None)

    def reset(self, cfg: ControllerConfig) -> None:
        if self.policy in PF_POLICIES:
            get_table(self.tw.n_of(int(self.tw.path_id[0]) + 1), self.K)  # build outside the command timing
        self.base.reset(cfg)
        self.delay = getattr(self.base, "delay", None)
        tw = self.tw
        self.sg, self.sb = int(tw.sg[0]), int(tw.sb)
        self.off = self.sg - self.sb
        self.T = float(tw.T[0])
        self.strict = bool(tw.tp["strict_cmp"][0])
        self.pfs = {}

    def diagnostics(self) -> dict:
        return self.base.diagnostics()

    # -- particle filters ----------------------------------------------------------------------------------
    def _pf(self, pid: int) -> JunctionPF:
        pf = self.pfs.get(pid)
        if pf is None:
            t0 = time.perf_counter()
            tw = self.tw
            p0 = tw.p0_of(pid)
            tab = get_table(tw.n_of(pid), self.K)
            rng = np.random.default_rng([self.seed, pid])
            seeds, pts = make_particles(rng, p0, tab, self.S, int(tw.pane_w[0]), int(tw.pane_h[0]), tw.inset)
            pf = JunctionPF(pts, self.sg, self.T, self.strict, self.sb, seeds=seeds, kappa=self.kappa,
                            eps=self.eps, cmd_lo=tuple(tw.box_lo[0]), cmd_hi=tuple(tw.box_hi[0]))
            self.pfs[pid] = pf
            for old in [p for p in self.pfs if p < pid - 1]:
                del self.pfs[old]
            self.bank_ms.append(1e3 * (time.perf_counter() - t0))
        return pf

    def observe(self, t_us: int, gx: int, gy: int, f8: int, f9: int, ex: bool, ey: bool) -> None:
        self.base.observe(t_us, gx, gy, f8, f9, ex, ey)
        if self.policy not in ("passive", "greedy", "infogain", "voi"):
            return
        t0 = time.perf_counter()
        sp, sk, fp, fk, bx, by = self.tw.last_meta
        pf = self.pfs.get(sp)
        used = False
        if pf is not None and 0 <= sk < pf.K and sk not in pf.seen_snap:
            pf.condition_snapshot(sk, (gx, gy))
            used = True
        if self.policy in ("greedy", "infogain", "voi"):
            pf = self.pfs.get(fp)
            if pf is not None and 0 <= fk < pf.K and fk not in pf.seen_flag:
                pf.condition_flags(fk, (bx, by), bool(ex), bool(ey))
                used = True
        if used:
            self.obs_ms.append(1e3 * (time.perf_counter() - t0))

    def command(self, t_us: int) -> tuple[int, int]:
        tb = time.perf_counter()
        x, y = self.base.command(t_us)
        self.base_ms.append(1e3 * (time.perf_counter() - tb))
        if self.policy == "lead":
            return x, y
        tw = self.tw
        t0 = time.perf_counter()
        ticks = tw.scored_ticks(t_us + self.lag_us, t_us + self.lag_us + self.clock_us)
        if not ticks:
            ticks = tw.scored_ticks(t_us + self.lag_us, float("inf"), max_n=1)
        win = [(p, k) for p, k, _t in ticks if p >= self.first_pid and (self.window <= 0 or k < self.window)]
        if not win:
            return x, y
        pid = win[0][0]
        win = [(p, k) for p, k in win if p == pid]
        if self.policy == "oracle":
            g = tw.true_green(pid, win[0][1])
            if g is None:
                return x, y
            c = g
            info: dict = {"p_in": 1.0}
            pf = None
        elif self.policy == "hold":
            c = np.asarray(tw.p0_of(pid), np.int64)
            info = {"p_in": float("nan")}
            pf = None
        else:
            tp = time.perf_counter()
            pf = self._pf(pid)
            t0 += time.perf_counter() - tp  # the bank is per junction (built ahead in a live client): not per command
            if self.policy == "voi":
                c, info = pf.choose_voi([(k, 1.0) for _p, k in win], lookahead=self.lookahead, gamma=self.gamma)
            else:
                lam = self.lam if self.policy == "infogain" else 0.0
                c, info = pf.choose([(k, 1.0) for _p, k in win], lam=lam)
        cmd = np.clip(c + self.off, tw.box_lo[0], tw.box_hi[0])
        X, Y = int(cmd[0]), int(cmd[1])
        if self.delay is not None and self.delay.log:  # keep lead's command log (delay / in-flight) truthful
            self.delay.log[-1].x, self.delay.log[-1].y = X, Y
        ms = 1e3 * (time.perf_counter() - t0)
        k0 = win[0][1]
        if pf is not None:
            m, sd = pf.moments(k0)
            self.decisions.append((pid, k0, int(t_us), int(c[0]), int(c[1]), float(info["p_in"]), pf.ess(),
                                   float(np.hypot(sd[0], sd[1])), pf.entropy(), pf.n_snap, pf.n_flag, ms))
            if pid in self.record_pids:
                w = pf.w
                pos = (np.arange(400) + 0.5) / 400  # systematic resample: an unweighted picture of the posterior
                top = np.minimum(np.searchsorted(np.cumsum(w), pos), w.size - 1)
                self.traces.setdefault(pid, []).append({
                    "k": k0, "t_us": int(t_us), "c": [int(c[0]), int(c[1])], "p_in": float(info["p_in"]),
                    "pts": pf.pts[top, k0].tolist(), "w": w[top].tolist(), "mean": m.tolist(),
                    "n_snap": pf.n_snap, "n_flag": pf.n_flag, "ess": pf.ess()})
        else:
            self.decisions.append((pid, k0, int(t_us), int(c[0]), int(c[1]), float(info["p_in"]), float("nan"),
                                   float("nan"), float("nan"), 0, 0, ms))
        return X, Y


# ============================================================================================ harness
@dataclass
class StudyResult:
    policy: str
    speed: int
    size: float
    seed: int
    window: int
    lam: float
    errors: list[float]
    path_ticks: list[int]
    ticks: np.ndarray
    packets: np.ndarray
    path_info: dict
    decisions: np.ndarray
    bank_ms: list[float]
    two_t: float
    lim: int
    sg: int
    seconds: float
    d_true_ms: float
    traces: dict = field(default_factory=dict)
    obs_ms: list = field(default_factory=list)
    base_ms_median: float = float("nan")
    pane: tuple = (1520, 1170)
    strict: bool = True
    box: tuple = ((28, 28), (1492, 1142))

    def summary(self, first_pid: int = 1) -> dict:
        e = np.asarray(self.errors[first_pid:], float)
        return {"policy": self.policy, "speed": self.speed, "size": self.size, "n_paths": int(e.size),
                "mean": float(e.mean()) if e.size else float("nan"), "seconds": self.seconds}


def run_study(policy: str, speed: int, size: float, n_paths: int = 240, seed: int = 100_000, window: int = 20,
              profile: str = "nominal", command_clock_ms: float = 5.5, max_inflight: int = 1,
              max_idle_ms: float = 20.0, S: int = 2048, K: int = 48, lam: float = 0.0, kappa: float = 1.0,
              eps: float = 0.01, record_pids=(), pf_seed: int = 7, first_pid: int = 1, gamma: float = 1.0,
              lookahead: int = 2,
              max_packets: int = 5_000_000) -> StudyResult:
    """Run ``lead`` (+ a junction policy) on one cell until ``n_paths`` paths completed; see the module docstring.
    Path 0 (cold start from (0, 0)) is run like every other path but excluded from the junction statistics."""
    spec = load_spec(REPO / "configs" / "spec.yaml")
    profiles = load_profiles(REPO / "configs" / "sim_profiles.yaml")
    tw = StudyTwin(1, spec, profiles[profile], int(seed), speed=int(speed), size=float(size))
    obs_mode = "abs_diff" if bool(tw.tp["obs_abs_diff"][0]) else "blue_pos"
    cfg = ControllerConfig(speed=int(speed), size=float(size), obs_mode=obs_mode,
                           pane_w_guess=int(spec["geometry"]["pane_w"]["value"]),
                           pane_h_guess=int(spec["geometry"]["pane_h"]["value"]),
                           tick_ms_guess=float(spec["timing_ms"]["ui_tick"]["value"]),
                           snapshot_ms_guess=float(spec["timing_ms"]["tx_snapshot_refresh"]["value"]))
    base = make("lead", profile=profile, tuned=True)
    ctrl = JunctionController(base, tw, policy, window=window, S=S, K=K, lam=lam, kappa=kappa, eps=eps,
                              seed=pf_seed, clock_ms=command_clock_ms, record_pids=record_pids,
                              first_pid=first_pid, gamma=gamma, lookahead=lookahead)
    ctrl.reset(cfg)
    t_send: dict[int, int] = {}
    d_true: list[float] = []
    clock_us = round(command_clock_ms * MS)
    max_idle_us = round(max_idle_ms * MS)
    t_last_send = -(10**12)
    t_cmd = None
    n_pk = 0
    t0 = time.perf_counter()

    def send(t_us: int) -> None:
        nonlocal t_last_send
        if int(ctrl.delay.inflight) > max_inflight and t_us - t_last_send < max_idle_us:
            return
        t_last_send = int(t_us)
        x, y = ctrl.command(int(t_us))
        seq = int(tw.send_command(x, y, np.array([t_us], np.int64))[0])
        t_send[seq] = int(t_us)

    def drain() -> None:
        log = tw.drain_applied_log()
        for rec in log[log["kind"] == KIND_P]:
            ts = t_send.pop(int(rec["seq"]), None)
            if ts is not None:
                d_true.append((int(rec["t_apply_us"]) - ts) / MS)

    def observe(pkt) -> None:
        ctrl.observe(int(pkt.t_us[0]), int(pkt.gx[0]), int(pkt.gy[0]), int(pkt.f8[0]), int(pkt.f9[0]),
                     bool(pkt.ex[0]), bool(pkt.ey[0]))

    while len(tw.path_done) < n_paths and n_pk < max_packets:
        if t_cmd is None:
            pkt = tw.next_packet()
            n_pk += 1
            observe(pkt)
            t_cmd = int(pkt.t_us[0] + tw.client_delay_us()[0])
        tw.advance_to(np.array([t_cmd], np.int64))
        while tw.pq_count[0] > 0 and tw.pq_t[0, tw.pq_head[0]] <= t_cmd:
            pkt = tw.next_packet()
            n_pk += 1
            observe(pkt)
        send(t_cmd)
        t_cmd += clock_us
        if n_pk % 64 == 0:
            drain()
    drain()
    done = tw.path_done[:n_paths]
    last_pid = done[-1][0] if done else -1
    ticks = np.array(tw.tick_rows, TICK_DTYPE)
    ticks = ticks[ticks["pid"] <= last_pid]
    pk = np.array(tw.pkt_rows, PKT_DTYPE)
    dec = np.array(ctrl.decisions, float).reshape(-1, 12)
    return StudyResult(policy=policy, speed=int(speed), size=float(size), seed=int(seed), window=int(window),
                       lam=float(lam), errors=[e for _p, e, _n in done], path_ticks=[n for _p, _e, n in done],
                       ticks=ticks, packets=pk, path_info={p: v for p, v in tw.path_info.items() if p <= last_pid},
                       decisions=dec, bank_ms=ctrl.bank_ms, two_t=2.0 * float(tw.T[0]), lim=_lim(tw), sg=int(tw.sg[0]), seconds=time.perf_counter() - t0,
                       d_true_ms=float(np.mean(d_true)) if d_true else float("nan"), traces=ctrl.traces,
                       obs_ms=ctrl.obs_ms, base_ms_median=float(np.median(ctrl.base_ms)) if ctrl.base_ms else float("nan"),
                       pane=(int(tw.pane_w[0]), int(tw.pane_h[0])), strict=bool(tw.tp["strict_cmp"][0]),
                       box=(tuple(int(v) for v in tw.box_lo[0]), tuple(int(v) for v in tw.box_hi[0])))


def _lim(tw: StudyTwin) -> int:
    return inside_limit(float(tw.T[0]), bool(tw.tp["strict_cmp"][0]))
