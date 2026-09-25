"""B = 1 packet-loop harness for any ``Controller`` against ``VecTwin`` with ground-truth diagnostics.

``run_episode`` drives one controller on one cell (profile, speed, size) until ``n_paths`` paths completed:
per packet ``observe``; ``command`` either once per packet (``command_clock_ms=None``) or on a client clock
(the controller is called between packets too).  A send is skipped while more than ``max_inflight`` commands
are pending (the client-side substitute for a send gate; a 5.5 ms clock against a 5–8 ms RX floor would back up).

Diagnostics against the twin's ground truth (a :class:`RecordingTwin` wraps the event handlers; ``chase/sim`` is
untouched): per-path Error % (the app's own counters), the tick-period / N / delay estimation errors, the
junction timing errors (the controller's first-tick time estimate and its end-of-path prediction vs the true
tick times), and where the flagged ticks are: within ``junction_ticks`` of a path start
("junction"), "timing" (the active command would have been inside one tick earlier or later), or "forecast".
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from chase.classical.base import Controller, ControllerConfig
from chase.classical.eval_grid import AckGuard
from chase.classical.registry import make
from chase.sim import bounds
from chase.sim.core import KIND_P, MS, VecTwin, load_spec
from chase.sim.timing import load_profiles

__all__ = ["EpisodeResult", "RecordingTwin", "markdown_table", "run_episode", "run_grid"]

REPO = Path(__file__).resolve().parents[2]
TICK_DTYPE = np.dtype([("gtick", np.int64), ("t_us", np.int64), ("path_id", np.int64), ("tick", np.int64),
                       ("gx", np.int32), ("gy", np.int32), ("bx", np.int32), ("by", np.int32), ("flag", np.bool_),
                       ("seq", np.int64)])
_SPEC: dict | None = None
_PROFILES: dict | None = None


def _spec_profiles() -> tuple[dict, dict]:
    global _SPEC, _PROFILES
    if _SPEC is None:
        _SPEC = load_spec(REPO / "configs" / "spec.yaml")
        _PROFILES = load_profiles(REPO / "configs" / "sim_profiles.yaml")
    return _SPEC, _PROFILES


class RecordingTwin(VecTwin):
    """B = 1 twin recording every scored tick, path completions, snapshot refreshes and the active command."""

    def _alloc(self) -> None:
        super()._alloc()
        self.active_seq = np.full(self.B, -1, np.int64)
        self.gtick = 0
        self.tick_rows: list[tuple] = []
        self.path_done: list[tuple[int, float, int]] = []  # (path_id, error %, ticks)
        self.refresh_log: list[tuple[int, int]] = []  # (t_tx_us, gtick of the green in the NEW snap_prev)
        self._snap_tick = [0, 0]  # gtick of snap_cur / snap_prev

    def _ui_tick(self, e) -> None:
        pid0 = int(self.path_id[0])
        err0, tk0 = int(self.err_cnt[0]), int(self.ticks[0])
        t_tick = int(self.t_ui[0])  # this tick's time (the handler schedules the next one)
        super()._ui_tick(e)
        if self.path_id[0] != pid0:
            self.path_done.append((pid0, 100.0 * err0 / max(tk0, 1), tk0))
        elif self.ticks[0] > tk0:
            self.gtick += 1
            self.tick_rows.append((self.gtick, t_tick, int(self.path_id[0]), int(self.ticks[0]),
                                   int(self.green_pos[0, 0]), int(self.green_pos[0, 1]), int(self.blue_pos[0, 0]),
                                   int(self.blue_pos[0, 1]), bool(self.ex[0] | self.ey[0]), int(self.active_seq[0])))

    def _tx_step(self, e) -> None:
        t_last = int(self.t_snap_last[0])
        super()._tx_step(e)
        if int(self.t_snap_last[0]) != t_last:  # a refresh happened: snap_prev <- old snap_cur
            self._snap_tick[1] = self._snap_tick[0]
            self._snap_tick[0] = self.gtick
            self.refresh_log.append((int(self.t_snap_last[0]), self._snap_tick[1]))

    def _rx_step(self, e, is_apply) -> None:
        n0 = len(self.applied_log)
        super()._rx_step(e, is_apply)
        for chunk in self.applied_log[n0:]:
            p = chunk[chunk["kind"] == KIND_P]
            if p.size:
                self.active_seq[0] = p["seq"][-1]


@dataclass
class EpisodeResult:
    name: str
    profile: str
    speed: int
    size: float
    command_clock_ms: float | None
    seed: int
    errors: list[float]
    mean: float
    p95: float
    pass_rate: float
    n_ticks: int
    n_flagged: int
    junction_share: float
    timing_share: float
    forecast_share: float
    tick_ms_true: float
    tick_ms_hat: float
    n_true: int
    n_hat: int
    d_true_ms: float
    d_hat_ms: float
    junction_t_err_ms: float
    end_pred_err_ms: float
    n_junctions_true: int
    n_junctions_detected: int
    n_skipped: int
    seconds: float
    cmd_ms: float
    extra: dict = field(default_factory=dict)

    def row(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("errors", "extra")}
        return d


def _cfg_for(tw: RecordingTwin, spec: dict, speed: int, size: float, speed_belief: int | None) -> ControllerConfig:
    obs_mode = "abs_diff" if bool(tw.tp["obs_abs_diff"][0]) else "blue_pos"
    return ControllerConfig(speed=int(speed if speed_belief is None else speed_belief), size=float(size),
                            obs_mode=obs_mode, pane_w_guess=int(spec["geometry"]["pane_w"]["value"]),
                            pane_h_guess=int(spec["geometry"]["pane_h"]["value"]),
                            tick_ms_guess=float(spec["timing_ms"]["ui_tick"]["value"]),
                            snapshot_ms_guess=float(spec["timing_ms"]["tx_snapshot_refresh"]["value"]))


def run_episode(ctrl: Controller | str, profile: str, speed: int, size: float, n_paths: int = 16,
                seed: int = 100_000, command_clock_ms: float | None = None, max_inflight: int = 3,
                speed_belief: int | None = None, junction_ticks: int = 20, max_packets: int = 3_000_000,
                ctrl_kw: dict | None = None, mode: str = "testing") -> EpisodeResult:
    """Run ``ctrl`` (a Controller or a registry name) on one cell; see the module docstring."""
    spec, profiles = _spec_profiles()
    tw = RecordingTwin(1, spec, profiles[profile], int(seed), speed=int(speed), size=float(size), mode=mode)
    if isinstance(ctrl, str):
        ctrl = make(ctrl, **(ctrl_kw or {}))
    cfg = _cfg_for(tw, spec, speed, size, speed_belief)
    ctrl.reset(cfg)
    t_send: dict[int, int] = {}
    d_true: list[float] = []
    d_hats: list[float] = []
    n_skipped = 0
    n_pk = 0
    cmd_secs = 0.0
    n_cmd = 0
    t0 = time.perf_counter()
    clock_us = None if command_clock_ms is None else round(command_clock_ms * MS)
    t_cmd = None
    own = getattr(ctrl, "lat", None) or getattr(ctrl, "delay", None)
    # a controller without its own in-flight count (echo, foreign ones) gets the harness-side AckGuard
    # (client-observable data only) so a command clock faster than the RX floor cannot queue without bound
    guard = None if hasattr(own, "inflight") else AckGuard(obs_mode=cfg.obs_mode, max_inflight=max_inflight)

    def inflight() -> int:
        return int(own.inflight) if guard is None else guard.inflight

    def send(t_us: int) -> None:
        nonlocal n_skipped, cmd_secs, n_cmd
        if guard is not None:
            if not guard.may_send(t_us / MS):
                n_skipped += 1
                return
        elif inflight() > max_inflight:
            n_skipped += 1
            return
        c0 = time.perf_counter()
        x, y = ctrl.command(int(t_us))
        cmd_secs += time.perf_counter() - c0
        n_cmd += 1
        if guard is not None:
            guard.record_command(t_us / MS, int(x), int(y))
        seq = int(tw.send_command(x, y, np.array([t_us], np.int64))[0])
        t_send[seq] = int(t_us)
        last = getattr(ctrl, "last", None)
        lat = getattr(ctrl, "lat", None) or getattr(ctrl, "delay", None)
        if isinstance(last, dict) and "d_used_ms" in last:
            d_hats.append(float(last["d_used_ms"]))
        elif lat is not None:
            d_hats.append(float(lat.d_hat if hasattr(lat, "d_hat") else lat.d_hat_ms))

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
    secs = time.perf_counter() - t0

    done = tw.path_done[:n_paths]
    errs = np.array([e for _pid, e, _n in done], float)
    last_pid = done[-1][0] if done else -1
    rows = np.array(tw.tick_rows, TICK_DTYPE)
    rows = rows[rows["path_id"] <= last_pid]
    two_t = 2.0 * float(tw.T[0])
    off = int(tw.sg[0]) - tw.sb
    strict = bool(tw.tp["strict_cmp"][0])
    j_share, t_share, f_share, n_flag = _budget(rows, two_t, off, strict, junction_ticks)
    diag = {k: v for k, v in ctrl.diagnostics().items() if isinstance(v, (int, float, np.integer, np.floating))}
    j_err, e_err = _junction_errors(rows, getattr(ctrl, "path_log", []))
    n_junc_true = int(np.sum(np.diff(rows["path_id"]) != 0)) if rows.size else 0
    return EpisodeResult(
        name=getattr(ctrl, "name", "?"), profile=profile, speed=int(speed), size=float(size),
        command_clock_ms=command_clock_ms, seed=int(seed), errors=errs.tolist(),
        mean=float(errs.mean()) if errs.size else float("nan"),
        p95=float(np.percentile(errs, 95)) if errs.size else float("nan"),
        pass_rate=float((errs < 1.0).mean()) if errs.size else float("nan"),
        n_ticks=int(rows.size), n_flagged=int(n_flag), junction_share=j_share, timing_share=t_share,
        forecast_share=f_share, tick_ms_true=float(tw.tp["ui_tick"][0]),
        tick_ms_hat=float(diag.get("tick_ms_hat", float("nan"))), n_true=int(tw.n[0]),
        n_hat=int(diag.get("n_hat", -1)), d_true_ms=float(np.mean(d_true)) if d_true else float("nan"),
        d_hat_ms=float(np.mean(d_hats[-200:])) if d_hats else float("nan"), junction_t_err_ms=j_err,
        end_pred_err_ms=e_err, n_junctions_true=n_junc_true,
        n_junctions_detected=int(diag.get("n_junctions", -1)), n_skipped=n_skipped, seconds=secs,
        cmd_ms=1e3 * cmd_secs / max(n_cmd, 1),
        extra={"n_packets": n_pk, "d_true_last_ms": float(np.mean(d_true[-200:])) if d_true else float("nan"),
               **{k: float(v) for k, v in diag.items()}},
    )


def _budget(rows: np.ndarray, two_t: float, off: int, strict: bool, junction_ticks: int):
    if rows.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    flagged = rows[rows["flag"]]
    n_flag = int(flagged.size)
    if n_flag == 0:
        return 0.0, 0.0, 0.0, 0
    junction = flagged["tick"] <= junction_ticks
    # timing: the same blue would have been inside against the green one tick earlier or later
    idx = np.searchsorted(rows["gtick"], flagged["gtick"])
    sg = off + 20
    timing = np.zeros(n_flag, bool)
    T = two_t / 2.0
    for k, i in enumerate(idx):
        b = np.array([flagged["bx"][k], flagged["by"][k]])
        for j in (i - 1, i + 1):
            if 0 <= j < rows.size and rows["path_id"][j] == flagged["path_id"][k]:
                g = np.array([rows["gx"][j], rows["gy"][j]])
                ex, ey = bounds.flags(g, b, sg, 20, T, strict)
                if not (bool(ex) or bool(ey)):
                    timing[k] = True
                    break
    j_share = float(junction.mean())
    t_share = float((timing & ~junction).mean())
    f_share = float((~timing & ~junction).mean())
    return j_share, t_share, f_share, n_flag


def _junction_errors(rows: np.ndarray, path_log: list[tuple[float, float]]) -> tuple[float, float]:
    """Median |error| (ms) of the controller's first-tick time estimate and its last-tick prediction per path
    (controller frame = app time + ν; the twin's tick times are app time), matched to the nearest true path."""
    if rows.size == 0 or not path_log:
        return float("nan"), float("nan")
    pids = np.unique(rows["path_id"])
    firsts, lasts = [], []
    for pid in pids:
        r = rows[rows["path_id"] == pid]
        firsts.append(r["t_us"][0] / MS)
        lasts.append(r["t_us"][-1] / MS)
    firsts = np.array(firsts)
    lasts = np.array(lasts)
    ef, ee = [], []
    for t_first, t_end in path_log:
        i = int(np.argmin(np.abs(firsts - t_first)))
        ef.append(abs(firsts[i] - t_first))
        ee.append(abs(lasts[i] - t_end))
    return float(np.median(ef)), float(np.median(ee))


def run_grid(names, profiles, cells, n_paths: int = 16, seed: int = 100_000, clocks=(None,), workers: int = 1,
             ctrl_kws: dict | None = None, **kw) -> list[EpisodeResult]:
    """All (name, profile, (speed, size), clock) combinations; the same twin seed per cell (common random numbers)."""
    jobs = [(nm, pf, sp, sz, ck) for nm in names for pf in profiles for (sp, sz) in cells for ck in clocks]
    args = [(nm, pf, sp, sz, dict(kw, command_clock_ms=ck, n_paths=n_paths, seed=seed,
                                   ctrl_kw=(ctrl_kws or {}).get(nm))) for nm, pf, sp, sz, ck in jobs]
    if workers <= 1:
        return [_job(a) for a in args]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return list(ex.map(_job, args))


def _job(a) -> EpisodeResult:
    nm, pf, sp, sz, kw = a
    return run_episode(nm, pf, sp, sz, **kw)


def markdown_table(results: list[EpisodeResult]) -> str:
    hdr = ("| ctrl | profile | speed,size | clock | mean % | p95 % | pass | junc | timing | fcst | T̂/T | N̂/N | "
           "d̂/d ms | junc err ms | end err ms | ms/cmd |")
    sep = "|" + "---|" * 16
    lines = [hdr, sep]
    for r in results:
        ck = "-" if r.command_clock_ms is None else f"{r.command_clock_ms:g}"
        lines.append(
            f"| {r.name} | {r.profile} | ({r.speed},{r.size:g}) | {ck} | {r.mean:.2f} | {r.p95:.2f} | "
            f"{r.pass_rate:.2f} | {r.junction_share:.2f} | {r.timing_share:.2f} | {r.forecast_share:.2f} | "
            f"{r.tick_ms_hat:.2f}/{r.tick_ms_true:.2f} | {r.n_hat}/{r.n_true} | {r.d_hat_ms:.1f}/{r.d_true_ms:.1f} | "
            f"{r.junction_t_err_ms:.1f} | {r.end_pred_err_ms:.1f} | {r.cmd_ms:.2f} |")
    return "\n".join(lines)
