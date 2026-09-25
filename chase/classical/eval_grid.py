"""Registry-driven grid evaluation of classical controllers on the digital twin (plans/06-evaluation.md).

One *cell* = (profile, speed, size).  A controller is run through a private B = 1 packet loop
(:func:`run_cell`) until ``n_paths`` paths have completed; the twin is seeded with the cell seed (≥ 100000 for
evaluation) so every controller in a cell sees the same paths and — as long as it sends on the same schedule —
the same timing realisation (common random numbers; see NOTES_filters.md for the caveat with the in-flight
guard).  Two send schedules: one command per received packet (default) or a client command clock
(``command_clock_ms``), in both cases skipping a send when more than ``max_inflight`` commands are pending
(a client-side substitute for the RL gate: with a 5–8 ms RX floor an unguarded 5.5 ms clock backs up; 1 keeps
the queueing delay at one RX floor and costs nothing when the RX keeps up).

Per cell the result carries the app's metric per path (Error % = flagged ticks / ticks, from the twin's own
counters), mean / p95 / pass rate (< 1 %) with a bootstrap 95 % CI, and an **error budget** from the twin's
per-tick ground truth (:class:`_RecordingTwin`):

* ``junction_share``: flagged ticks within ±``junction_ticks`` (5) of a path boundary / all flagged ticks, and
  ``transient_share`` the same within ±``transient_ticks`` (20 ≈ the delay + one snapshot interval after a
  junction, where the velocity is unknown to any causal filter);
* misses split into ``timing`` (the command that was active would have been inside at the previous or the
  next tick: the forecast was right, its timing was off by one tick), ``forecast`` (inside at none of the
  three), ``dither_clip`` (the controller's own integer estimate ĝ would have been inside but the dithered /
  clamped command was not) and ``none`` (no command active yet);
* mean forecast horizon, d̂ and the true send → apply delay for the controller's diagnostics.
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from chase.classical.base import ControllerConfig
from chase.classical.delay import DelayEstimator
from chase.classical.registry import make
from chase.sim.core import KIND_P, MS, VecTwin, load_spec
from chase.sim.timing import load_profiles

__all__ = ["CellResult", "bootstrap_ci", "markdown_table", "run_cell", "run_grid"]

REPO = Path(__file__).resolve().parents[2]
TICK_DTYPE = np.dtype(
    [("path_id", np.int64), ("tick", np.int64), ("idx", np.int32), ("plen", np.int32), ("gx", np.int32),
     ("gy", np.int32), ("bx", np.int32), ("by", np.int32), ("flag", np.bool_), ("seq", np.int64)]
)


class _RecordingTwin(VecTwin):
    """B = 1 twin recording one row per scored UI tick (true green / blue / flag / active command) and the
    Error % of every completed path.  ``chase/sim/*`` is untouched: the event handlers are wrapped."""

    def _alloc(self) -> None:
        super()._alloc()
        self.active_seq = np.full(self.B, -1, np.int64)
        self.tick_rows: list[tuple] = []
        self.path_done: list[tuple[int, float, int]] = []  # (path_id, error %, ticks)

    def _ui_tick(self, e) -> None:
        pid0 = self.path_id[e].copy()
        err0 = self.err_cnt[e].copy()
        tk0 = self.ticks[e].copy()
        super()._ui_tick(e)
        for i, b in enumerate(e):
            if self.path_id[b] != pid0[i]:
                self.path_done.append((int(pid0[i]), 100.0 * err0[i] / max(tk0[i], 1), int(tk0[i])))
            elif self.ticks[b] > tk0[i]:
                self.tick_rows.append((int(self.path_id[b]), int(self.ticks[b]), int(self.idx[b] - 1),
                                       int(self.plen[b]), int(self.green_pos[b, 0]), int(self.green_pos[b, 1]),
                                       int(self.blue_pos[b, 0]), int(self.blue_pos[b, 1]),
                                       bool(self.ex[b] | self.ey[b]), int(self.active_seq[b])))

    def _rx_step(self, e, is_apply) -> None:
        n0 = len(self.applied_log)
        super()._rx_step(e, is_apply)
        for chunk in self.applied_log[n0:]:
            p = chunk[chunk["kind"] == KIND_P]
            if p.size:
                self.active_seq[p["env"]] = p["seq"]


@dataclass
class CellResult:
    name: str
    profile: str
    speed: int
    size: float
    command_clock_ms: float | None
    n_paths: int
    errors: list[float]
    mean: float
    p95: float
    pass_rate: float
    ci_lo: float
    ci_hi: float
    n_ticks: int
    n_flagged: int
    junction_share: float
    transient_share: float
    budget: dict[str, float]
    horizon_ms: float
    d_hat_ms: float
    d_true_ms: float
    n_junctions_detected: int
    n_skipped: int
    seconds: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean of ``x`` (used on the pass indicator)."""
    x = np.asarray(x, float)
    if x.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 100 * alpha / 2)), float(np.percentile(m, 100 * (1 - alpha / 2)))


def _pred_of(ctrl) -> tuple[float, float]:
    """The controller's own integer green estimate for the command it just produced (NaN if unknown)."""
    last = getattr(ctrl, "last", None)
    if isinstance(last, dict) and "base_x" in last:
        return float(last["base_x"]), float(last["base_y"])
    try:
        d = ctrl.diagnostics()
    except (AttributeError, TypeError, KeyError):  # pragma: no cover - foreign controllers
        return float("nan"), float("nan")
    for kx, ky in (("base_x", "base_y"), ("pred_x", "pred_y")):
        if kx in d and ky in d:
            return float(d[kx]), float(d[ky])
    return float("nan"), float("nan")


def _inflight(ctrl, fallback: DelayEstimator | None = None) -> int:
    """Commands pending at the app: the controller's own estimate, else the harness's client-side one."""
    d = getattr(ctrl, "delay", None)
    if d is not None and hasattr(d, "inflight"):
        return int(d.inflight)
    return int(fallback.inflight) if fallback is not None else 0


def _error_budget(rows: np.ndarray, preds: dict[int, tuple[float, float]], cmds: dict[int, tuple[int, int]],
                  two_t: float, offset: int, strict: bool, box_lo: np.ndarray, box_hi: np.ndarray,
                  junction_ticks: int, transient_ticks: int = 20) -> tuple[float, float, dict[str, float], int, int]:
    """See the module docstring.  Returns (junction share, transient share, budget shares, n_flagged, n_ticks)."""
    n_ticks = int(rows.size)
    flagged = rows[rows["flag"]]
    n_flag = int(flagged.size)
    if n_flag == 0:
        return 0.0, 0.0, {"timing": 0.0, "forecast": 0.0, "dither_clip": 0.0, "none": 0.0}, 0, n_ticks

    def near(k: int) -> float:
        return float(np.mean((flagged["tick"] <= k) | (flagged["idx"] >= flagged["plen"] - 1 - k)))

    junction_share = near(junction_ticks)
    transient_share = near(transient_ticks)
    # neighbouring greens: rows are in time order for this single env; neighbours must be in the same path
    order = np.arange(rows.size)
    g = np.stack([rows["gx"], rows["gy"]], axis=1).astype(np.int64)
    pid = rows["path_id"]
    prev_ok = np.zeros(rows.size, bool)
    next_ok = np.zeros(rows.size, bool)
    prev_ok[1:] = pid[1:] == pid[:-1]
    next_ok[:-1] = pid[1:] == pid[:-1]
    g_prev = np.where(prev_ok[:, None], np.roll(g, 1, axis=0), g)
    g_next = np.where(next_ok[:, None], np.roll(g, -1, axis=0), g)
    fi = order[rows["flag"]]

    def inside(gg: np.ndarray, b: np.ndarray) -> np.ndarray:
        d = np.abs((gg - b) + offset)
        ok = d < two_t if strict else d <= two_t  # flagged iff D > T (strict) → inside iff |.| < 2T
        return ok[:, 0] & ok[:, 1]

    counts = {"timing": 0, "forecast": 0, "dither_clip": 0, "none": 0}
    b_cmd = np.full((fi.size, 2), np.nan)
    b_est = np.full((fi.size, 2), np.nan)
    for k, i in enumerate(fi):
        s = int(rows["seq"][i])
        if s < 0 or s not in cmds:
            continue
        b_cmd[k] = cmds[s]
        p = preds.get(s)
        if p is not None and not (np.isnan(p[0]) or np.isnan(p[1])):
            b_est[k] = (p[0] + offset, p[1] + offset)
    have = ~np.isnan(b_cmd[:, 0])
    counts["none"] = int((~have).sum())
    if have.any():
        bc = np.clip(b_cmd[have], box_lo, box_hi).astype(np.int64)
        idx = fi[have]
        in_now = inside(g[idx], bc)
        in_prev = inside(g_prev[idx], bc) & prev_ok[idx]
        in_next = inside(g_next[idx], bc) & next_ok[idx]
        be = b_est[have]
        have_est = ~np.isnan(be[:, 0])
        in_est = np.zeros(idx.size, bool)
        if have_est.any():
            in_est[have_est] = inside(g[idx][have_est], np.clip(be[have_est], box_lo, box_hi).astype(np.int64))
        timing = ~in_now & (in_prev | in_next)
        dither = ~in_now & ~timing & in_est
        forecast = ~in_now & ~timing & ~dither
        counts["timing"] = int(timing.sum())
        counts["dither_clip"] = int(dither.sum())
        counts["forecast"] = int(forecast.sum()) + int(in_now.sum())  # in_now but flagged: strictness/edge
    shares = {k: v / n_flag for k, v in counts.items()}
    return junction_share, transient_share, shares, n_flag, n_ticks


def run_cell(name: str, profile: str, speed: int, size: float, n_paths: int = 32, seed: int = 100_000,
             command_clock_ms: float | None = None, max_inflight: int = 1, ctrl_kw: dict | None = None,
             tuned: dict | str | None = None, spec: dict | None = None, profiles: dict | None = None,
             junction_ticks: int = 5, transient_ticks: int = 20, max_packets: int = 2_000_000,
             mode: str = "testing", max_idle_ms: float = 20.0) -> CellResult:
    """Run one controller on one cell (see the module docstring).  ``max_idle_ms``: the in-flight guard never
    keeps the client silent longer than this (SPEC §4: the app's 30 ms idle event)."""
    spec = spec or load_spec(REPO / "configs" / "spec.yaml")
    profiles = profiles or load_profiles(REPO / "configs" / "sim_profiles.yaml")
    prof = profiles[profile]
    tw = _RecordingTwin(1, spec, prof, int(seed), speed=int(speed), size=float(size), mode=mode)
    obs_mode = "abs_diff" if bool(tw.tp["obs_abs_diff"][0]) else "blue_pos"
    cfg = ControllerConfig(speed=int(speed), size=float(size), obs_mode=obs_mode,
                           pane_w_guess=int(spec["geometry"]["pane_w"]["value"]),
                           pane_h_guess=int(spec["geometry"]["pane_h"]["value"]),
                           tick_ms_guess=float(spec["timing_ms"]["ui_tick"]["value"]),
                           snapshot_ms_guess=float(spec["timing_ms"]["tx_snapshot_refresh"]["value"]))
    ctrl = make(name, profile=profile, tuned=tuned, **(ctrl_kw or {}))
    ctrl.reset(cfg)
    # controllers without a delay estimator (echo, foreign ones) get a harness-side one for the in-flight guard:
    # it sees only packets and the command log, exactly what a client can see
    guard = None if hasattr(getattr(ctrl, "delay", None), "inflight") else DelayEstimator(dither=False, obs_mode=obs_mode)
    preds: dict[int, tuple[float, float]] = {}
    cmds: dict[int, tuple[int, int]] = {}
    t_send: dict[int, int] = {}
    d_true: list[float] = []
    horizons: list[float] = []
    d_hats: list[float] = []
    n_skipped = 0
    n_pk = 0
    t0 = time.perf_counter()
    clock_us = None if command_clock_ms is None else round(command_clock_ms * MS)
    max_idle_us = round(max_idle_ms * MS)
    t_last_send = -(10**12)
    t_cmd = None

    def send(t_us: int) -> None:
        nonlocal n_skipped, t_last_send
        if _inflight(ctrl, guard) > max_inflight and t_us - t_last_send < max_idle_us:
            n_skipped += 1
            return
        t_last_send = int(t_us)
        x, y = ctrl.command(int(t_us))
        if guard is not None:
            guard.record_command(t_us / MS, int(x), int(y))
        seq = int(tw.send_command(x, y, np.array([t_us], np.int64))[0])
        cmds[seq] = (int(x), int(y))
        preds[seq] = _pred_of(ctrl)
        t_send[seq] = int(t_us)
        last = getattr(ctrl, "last", None)
        if isinstance(last, dict) and "horizon_ms" in last:
            horizons.append(float(last["horizon_ms"]))
        d = getattr(ctrl, "delay", None)
        if d is not None:
            d_hats.append(float(d.d_hat_ms))

    def drain() -> None:
        log = tw.drain_applied_log()
        for rec in log[log["kind"] == KIND_P]:
            ts = t_send.pop(int(rec["seq"]), None)
            if ts is not None:
                d_true.append((int(rec["t_apply_us"]) - ts) / MS)

    def observe(pkt) -> None:
        ctrl.observe(int(pkt.t_us[0]), int(pkt.gx[0]), int(pkt.gy[0]), int(pkt.f8[0]), int(pkt.f9[0]),
                     bool(pkt.ex[0]), bool(pkt.ey[0]))
        if guard is not None:
            guard.observe(int(pkt.t_us[0]) / MS, int(pkt.gx[0]), int(pkt.gy[0]), int(pkt.f8[0]), int(pkt.f9[0]))

    while len(tw.path_done) < n_paths and n_pk < max_packets:
        if clock_us is None:
            pkt = tw.next_packet()
            n_pk += 1
            observe(pkt)
            send(int(pkt.t_us[0] + tw.client_delay_us()[0]))
        else:
            if t_cmd is None:  # first command right after the first packet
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
    secs = time.perf_counter() - t0
    done = tw.path_done[:n_paths]
    errs = np.array([e for _pid, e, _n in done], float)
    last_pid = done[-1][0] if done else -1
    rows = np.array(tw.tick_rows, TICK_DTYPE)
    rows = rows[rows["path_id"] <= last_pid]
    two_t = 2.0 * float(tw.T[0])
    junction_share, transient_share, shares, n_flag, n_ticks = _error_budget(
        rows, preds, cmds, two_t, int(tw.sg[0]) - tw.sb, bool(tw.tp["strict_cmp"][0]), tw.box_lo[0], tw.box_hi[0],
        junction_ticks, transient_ticks)
    passed = (errs < 1.0).astype(float)
    lo, hi = bootstrap_ci(passed, seed=seed)
    diag = {}
    try:
        diag = {k: v for k, v in ctrl.diagnostics().items() if isinstance(v, (int, float, np.integer, np.floating))}
    except (AttributeError, TypeError, KeyError):  # pragma: no cover - foreign controllers
        diag = {}
    return CellResult(
        name=name, profile=profile, speed=int(speed), size=float(size), command_clock_ms=command_clock_ms,
        n_paths=int(errs.size), errors=errs.tolist(),
        mean=float(errs.mean()) if errs.size else float("nan"),
        p95=float(np.percentile(errs, 95)) if errs.size else float("nan"),
        pass_rate=float(passed.mean()) if errs.size else float("nan"), ci_lo=lo, ci_hi=hi,
        n_ticks=n_ticks, n_flagged=n_flag, junction_share=junction_share, transient_share=transient_share,
        budget=shares,
        horizon_ms=float(np.mean(horizons)) if horizons else float("nan"),
        d_hat_ms=float(np.mean(d_hats)) if d_hats else float("nan"),
        d_true_ms=float(np.mean(d_true)) if d_true else float("nan"),
        n_junctions_detected=int(diag.get("n_junctions", 0)), n_skipped=n_skipped, seconds=secs,
        extra={"n_packets": n_pk, "seed": int(seed), "obs_mode": obs_mode, **{k: float(v) for k, v in diag.items()}},
    )


def _job(args: tuple) -> CellResult:
    name, profile, speed, size, kw = args
    return run_cell(name, profile, speed, size, **kw)


def run_grid(names, profiles, cells, n_paths: int = 32, seed: int = 100_000, command_clock_ms=None,
             workers: int = 1, tuned=None, ctrl_kw: dict | None = None, **kw) -> list[CellResult]:
    """All controllers × profiles × cells (``cells`` = iterable of (speed, size)); ``command_clock_ms`` may be
    a list to run several send schedules.  Cell seeds: ``seed + cell index`` (same for every controller)."""
    clocks = command_clock_ms if isinstance(command_clock_ms, (list, tuple)) else [command_clock_ms]
    jobs = []
    for clock in clocks:
        for profile in profiles:
            for ci, (speed, size) in enumerate(cells):
                for name in names:
                    per = dict(ctrl_kw or {}).get(name, {}) if ctrl_kw and name in ctrl_kw else {}
                    jobs.append((name, profile, speed, size,
                                 dict(n_paths=n_paths, seed=seed + ci, command_clock_ms=clock, tuned=tuned,
                                      ctrl_kw=per, **kw)))
    if workers <= 1:
        return [_job(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_job, jobs, chunksize=1))


def markdown_table(results: list[CellResult], budget: bool = True) -> str:
    """One row per (clock, profile, cell, controller); the best controller per cell in bold."""
    if not results:
        return "(no results)\n"
    hdr = ["clock", "profile", "speed", "size", "ctrl", "mean %", "p95 %", "pass %", "95 % CI"]
    if budget:
        hdr += ["junction ±5", "transient ±20", "timing", "forecast", "dither/clip", "H ms", "d̂ ms", "d ms", "skip"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    groups: dict[tuple, list[CellResult]] = {}
    for r in results:
        groups.setdefault((r.command_clock_ms, r.profile, r.speed, r.size), []).append(r)
    for rs in groups.values():
        best = min(rs, key=lambda r: (r.mean if np.isfinite(r.mean) else np.inf))
        for r in rs:
            clock = "packet" if r.command_clock_ms is None else f"{r.command_clock_ms:g} ms"
            nm = f"**{r.name}**" if r is best and len(rs) > 1 else r.name
            row = [clock, r.profile, str(r.speed), f"{r.size:g}", nm, f"{r.mean:.2f}", f"{r.p95:.2f}",
                   f"{100 * r.pass_rate:.0f}", f"[{100 * r.ci_lo:.0f}, {100 * r.ci_hi:.0f}]"]
            if budget:
                b = r.budget
                row += [f"{100 * r.junction_share:.0f} %", f"{100 * r.transient_share:.0f} %",
                        f"{100 * b['timing']:.0f} %",
                        f"{100 * b['forecast']:.0f} %", f"{100 * b['dither_clip']:.0f} %",
                        f"{r.horizon_ms:.0f}", f"{r.d_hat_ms:.1f}", f"{r.d_true_ms:.1f}", str(r.n_skipped)]
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"
