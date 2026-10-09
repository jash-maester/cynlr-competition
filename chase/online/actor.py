"""ACTOR process of the online SAC agent: the real-time loop against the app.

    uv run python -m chase.online.actor --run-dir runs/online/<run>        (normally started by scripts/online_run.py)

Per tick (default 8 ms, event-driven: select() on the socket with a timeout to the next tick, never a sleep loop):
  decide commands sent >= 150 ms ago (applied / verified) -> trust region, responsiveness monitor, n-step assembler;
  build s_t (chase/online/state.py), close the previous step with r = mean packet reward during the step;
  a = policy(s_t) (train: stochastic, eval: deterministic, echo: 0); command = newest green + (Sg - 20) + a * A_MAX,
  clipped to the trust region inside the probed reach; one 'P' frame.
Around it: ReachProbe at connect / after reconnects / after 30 s of unrecovered hold; HOLD (the last applied in-range
command, no new offsets, nothing stored) while the applied share over 2 s is < 20 %; transition shards every 2 s;
weights reload on mtime change; packets + commands to hourly parquet logs; metrics.csv every 30 s and at every mode
change; actor_status.json every 5 s; events.jsonl for every mode / trust-region / connection change.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from chase.online.adapt import FastOffset
from chase.online.common import (
    CsvAppender,
    EventLog,
    atomic_write_json,
    keep_awake,
    load_config,
    mask,
    stop_requested,
)
from chase.online.explore import ExploreSchedule
from chase.online.flagfit import FlagFit
from chase.online.io import OnlineTcpBackend, RotatingSessionLogger, now_us
from chase.online.learned_lead import LearnedLead
from chase.online.limiter import ReachProbe, TrustRegion
from chase.online.perturb import Active, Perturber
from chase.online.policy import NumpyActor, load_weights
from chase.online.reward import (
    StepReward,
    size_from_offset,
    size_offset,
    speed_from_pace,
    speed_from_tolerance,
    tolerance_T,
)
from chase.online.schedule import mode_from_config
from chase.online.state import StateBuilder
from chase.online.transitions import MODE_CODE, NStepAssembler, ShardWriter, Step
from chase.online.verify import CommandTracker, PacketShare, ResponsivenessMonitor
from chase.platform_timing import enable_high_res_timer, tune_process
from chase.protocol import SIZE_MAX, SIZE_MIN, SPEED_MAX, SPEED_MIN


@dataclass(slots=True)
class _Prev:
    obs: np.ndarray
    act: np.ndarray
    cmd_id: int
    t_us: int
    mode: int
    unreachable: bool


class _Interval:
    """Metrics accumulated between two metrics.csv rows (one mode per row)."""

    def __init__(self) -> None:
        self.t0 = time.monotonic()
        self.n_pk = self.n_hit = 0
        self.n_pk_r = self.n_hit_r = self.n_pk_u = self.n_hit_u = 0
        self.d_sum = 0.0
        self.r_sum = 0.0
        self.n_cmd = 0
        self.n_dec = self.n_app = self.n_ver = 0
        self.n_stored = self.n_stored_ver = 0
        self.n_unreach_steps = 0
        self.acts: list[np.ndarray] = []
        self.late_ticks = 0


class Actor:
    def __init__(self, cfg: dict, run_dir: str | Path, host: str | None = None, port: int | None = None,
                 seconds: float | None = None) -> None:
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        app, ac, st = cfg["app"], cfg["actor"], cfg["state"]
        self.host = host or app["host"]
        self.port = int(port or app["port"])
        self.seconds = seconds
        self.tick_s = float(cfg["action"]["tick_ms"]) / 1000.0
        self.a_max = float(cfg["action"]["a_max_px"])
        self.off = size_offset(app["size"], app.get("blue_size"))
        self.two_T = 2.0 * tolerance_T(app["speed"], app["size"])
        self.ev = EventLog(self.run_dir / "events.jsonl")
        self.sb = StateBuilder(app["size"], app["speed"], st["scale_px"], st["k_snapshots"], st["m_commands"],
                               st["flag_history"], st.get("box_features", True),
                               adapt_features=st.get("adapt_features", False))
        self.obs_dim = self.sb.obs_dim
        self.tracker = CommandTracker(cfg["verify"]["window_ms"], cfg["verify"]["fresh_ms"])
        self.trust = TrustRegion.from_config(cfg["trust"])
        mo = cfg["monitor"]
        self.monitor = ResponsivenessMonitor(mo["window_s"], mo["low_frac"], mo["min_n"])
        self.hold_share = PacketShare(mo["recover_window_s"])
        self.rew = StepReward(self.two_T, cfg["reward"]["lam"], cfg["reward"]["cap"])
        self.asm = NStepAssembler(cfg["reward"]["n_step"], cfg["reward"]["gamma"])
        self.shards = ShardWriter(self.run_dir / "shards")
        self.rng = np.random.default_rng(int(ac.get("seed", 0)) + os.getpid())
        self.weights_path = self.run_dir / "weights.pt"
        self.policy = NumpyActor.initial(self.obs_dim, cfg["sac"], int(ac.get("seed", 0)))
        self.activation = cfg["sac"].get("activation", "relu")
        self._weights_mtime = 0
        self.n_weight_loads = 0
        self.logger = RotatingSessionLogger(self.run_dir / "log", ac["log_rotate_s"],
                                            {"host": self.host, "port": self.port, "obs_mode": "abs_diff"},
                                            enabled=bool(ac.get("log_packets", True)))
        self.metrics = CsvAppender(self.run_dir / "metrics.csv")
        self.be = OnlineTcpBackend(self.host, self.port, order=app.get("order", "big"), reconnect=False)
        self.prev: _Prev | None = None
        # decision gate (action.decide): "tick" = a new policy action every tick; "snapshot" = only when a new green
        # snapshot has arrived (or after decide_max_ms), re-sending the same command in between. The app keeps up
        # with ~25 position changes/s but backs up by ~0.5 s under 125 changing commands/s (measured on the laptop).
        self.decide = str(cfg["action"].get("decide", "tick"))
        self.decide_max_us = int(float(cfg["action"].get("decide_max_ms", 100.0)) * 1000)
        self.resend_every = max(1, int(cfg["action"].get("resend_every_ticks", 2)))
        self._dec_snap: int | None = None
        self._dec_t_us = 0
        self._dec_cmd: tuple[int, int] | None = None
        self._dec_mode = ""
        self.n_decisions = 0
        pc = cfg.get("perturb") or {}
        self.pert = Perturber(pc.get("schedule"), int(pc.get("seed", 0)))
        self._pert = Active()
        adc = cfg.get("adapt") or {}
        self.fast = FastOffset(**{k: adc[k] for k in ("window", "eta", "max_px", "lost_rate", "sweep_px",
                                                      "sweep_period_s", "min_decisions", "wide_search", "lock_on")
                                  if k in adc}) \
            if adc.get("enabled", False) else None
        lc_ = cfg.get("lead") or {}
        self.lead_tau_ms = float(lc_.get("tau_ms", 0.0)) if lc_.get("enabled", False) else 0.0
        self.lead_method = str(lc_.get("method", "twopoint"))
        self.lead_continuous = bool(lc_.get("continuous", False))
        # speed-scheduled lead (informed default, from the 28 Sep case studies): entries {max_speed, method, tau_ms,
        # continuous, resend_every}, the first whose max_speed >= the app speed applies; blind runs key it on the
        # measured green pace instead (entries {min_pace_px_s, ...}, checked in order)
        # learned green predictor (chase/online/learned_lead.py), used by lead entries with method "learned"
        llc = lc_.get("learned") or {}
        self.learned = None
        if llc.get("weights"):
            wp = Path(llc["weights"])
            if not wp.is_absolute():
                wp = Path(__file__).resolve().parents[2] / wp
            self.learned = LearnedLead(wp, h_ms=float(llc.get("h_ms", 85.0)), online=bool(llc.get("online", True)),
                                       lr=float(llc.get("lr", 3e-4)))
        self._ll_snap = None
        self._dec_lead = (0.0, 0.0)
        self._t_now_us = 0
        self.lead_schedule = list(lc_.get("schedule") or [])
        self.lead_schedule_by = str(lc_.get("schedule_by", "setting"))
        self._pace_ema = float("nan")
        self.pace_ema_w = float(lc_.get("pace_ema", 0.998))
        self.pace_max = float(lc_.get("pace_max_px_s", 3000.0))
        self.poly_min_snaps = int(lc_.get("poly_min_snaps", 4))
        self.poly_max_age_ms = float(lc_.get("poly_max_age_ms", 600.0))
        ffc = cfg.get("flagfit") or {}
        self.flagfit = FlagFit(**{k: v for k, v in ffc.items() if k in ("window", "every_s", "min_hits", "min_misses",
                                                                          "ema")}) if ffc.get("enabled") else None
        self.ff_apply = {k: bool(ffc.get(k, False)) for k in ("apply_offset", "apply_tau", "apply_tol",
                                                                     "feed_state")}
        self._ff_fits = 0
        self.ff_calib_below_px = float(ffc.get("tol_calib_below_px", 10.0))
        self.ff_calib_factor = float(ffc.get("tol_calib_factor", 1.0))
        self.ff_tight_px = float(ffc.get("tight_tol_px", 8.0))
        self.ff_tight_exit = float(ffc.get("tight_exit_factor", 1.25))
        self.ff_tol_clip = tuple(float(v) for v in ffc.get("tol_clip_px", (1.0, 60.0)))
        self.ff_tau_clip = tuple(float(v) for v in ffc.get("tau_clip_ms", (20.0, 120.0)))
        self._tight = False
        # entry needs tight_n consecutive qualifying fits at a slow pace with the offset layer not lost; a blind size
        # change briefly narrows the hit band (only a sliver overlaps), which read W 5 px at 300/70 and latched the
        # speed-500 lead there (blind sweep 6, 29 Sep)
        self.ff_tight_n = int(ffc.get("tight_n", 1))
        self.ff_tight_max_pace = float(ffc.get("tight_max_pace_px_s", 1e9))
        self.ff_tight_exit_pace = float(ffc.get("tight_exit_pace_px_s", 1e9))
        self._tight_count = 0
        # backlog guard: the extrapolated resend changes the command every 24 ms; when the app falls behind
        # (packets/s < backlog_min_pk_s) it is switched off until the rate recovers above backlog_resume_pk_s
        lg = cfg.get("lead") or {}
        self.backlog_min = float(lg.get("backlog_min_pk_s", 0.0))
        self.backlog_resume = float(lg.get("backlog_resume_pk_s", self.backlog_min + 7.0))
        self._pk_times: deque[float] = deque(maxlen=90)
        self._backlog = False
        self._ff_lost = False
        exc = cfg.get("explore") or {}
        self.explore = ExploreSchedule(**{k: v for k, v in exc.items() if k not in ("enabled", "known_tol")}) \
            if exc.get("enabled", False) else None
        self._last_sent: tuple[int, int] | None = None
        self._k_last = 1.0
        self._a_eff_last = self.a_max
        if self.explore is not None and cfg["app"].get("send_config", False) and exc.get("known_tol", True):
            self.explore.known_tol_px = self.two_T  # the app setting is ours: cap the noise by its tolerance
        self.mode = "start"
        self.hold = False
        self.hold_since = 0.0
        self.hold_cmd = (0, 0)
        self.last_applied: tuple[int, int] | None = None
        self.probe: ReachProbe | None = None
        self.probe_retry_at: float | None = None
        self.probe_retry_axes: tuple[int, ...] = ()
        self.n_probes = 0
        self.t0 = time.monotonic()
        self.iv = _Interval()
        self.tick_lag: deque[float] = deque(maxlen=4096)
        self.n_ticks = 0
        self.n_reconnects = 0
        self.n_exceptions = 0
        self._last_exc_log = 0.0
        self._t_shard = self._t_weights = self._t_status = self._t_stop = self._t_awake = 0.0
        self._t_metrics = time.monotonic()
        self._connected_once = False

    # ------------------------------------------------------------------------------------ helpers
    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def schedule_elapsed(self) -> float:
        """Seconds since the RUN started (supervisor's start_epoch; survives actor restarts), else since this actor."""
        ep = (self.cfg.get("run") or {}).get("start_epoch")
        return time.time() - float(ep) if ep else self.elapsed()

    def _log_exc(self, where: str, e: BaseException) -> None:
        self.n_exceptions += 1
        now = time.monotonic()
        if now - self._last_exc_log > 1.0:
            self._last_exc_log = now
            self.ev("exception", where=where, error=f"{type(e).__name__}: {e}", count=self.n_exceptions,
                    tb=traceback.format_exc(limit=6))

    def _send(self, x: int, y: int) -> tuple[int, int, int]:
        t = now_us()
        xs, ys = self.be.send_position(int(x), int(y))
        self._last_sent = (xs, ys)
        self.logger.log_command(t, "P", xs, ys)
        self.iv.n_cmd += 1
        return t, xs, ys

    def _apply_speed_click(self, speed: int | None = None, blocking: bool = True) -> None:
        """Experiment harness, not the agent: a 'C' frame sets the speed value but the app recomputes the green's
        pace only on a mouse event on its speed control, so an operator task (app.speed_click_task, a Windows
        scheduled task that clicks once into the speed field) is triggered after the frame. Mid-run it is started
        without waiting (the control loop must not stall: the app parks the blue after 30 ms without a command).
        No-op when unset."""
        task = self.cfg["app"].get("speed_click_task")
        if not task or sys.platform != "win32":
            return
        import subprocess

        cmd = ["schtasks", "/run", "/tn", str(task)]
        if blocking:
            time.sleep(0.5)
            rc = subprocess.run(cmd, capture_output=True, text=True, check=False).returncode
        else:
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            rc = None
        self.ev("speed_click", task=task, rc=rc, speed=int(speed if speed is not None else self.cfg["app"]["speed"]))

    def _apply_app_setting(self, speed: int, size: float) -> None:
        """Informed setting change (sweeps): the agent is told the new speed / size, as if it had set them itself:
        size offset, reward tolerance, state features and the exploration cap follow."""
        app = self.cfg["app"]
        app["speed"], app["size"] = int(speed), float(size)
        self.off = size_offset(size, app.get("blue_size"))
        self.two_T = 2.0 * tolerance_T(speed, size)
        self.rew.two_T = self.two_T
        self.sb.size, self.sb.speed = float(size), float(speed)
        if self.explore is not None:
            self.explore.known_tol_px = self.two_T
        if self.fast is not None:
            self.fast.c[:] = 0.0
        self._dec_cmd = None
        self.ev("app_setting", speed=int(speed), size=float(size), off=self.off, two_T=round(self.two_T, 3))

    # ------------------------------------------------------------------------------------ connection
    def _connect(self) -> bool:
        lo, hi = self.cfg["actor"]["reconnect_backoff_s"]
        wait = float(lo)
        while not self._should_stop():
            try:
                self.be.connect(self.host, self.port)
                if self.cfg["app"].get("send_config", False):
                    self.be.send_config(int(self.cfg["app"]["speed"]), float(self.cfg["app"]["size"]))
                    self._apply_speed_click()
                if self._connected_once:
                    self.n_reconnects += 1
                self._connected_once = True
                self.ev("connected", host=self.host, port=self.port, reconnects=self.n_reconnects)
                self.sb.reset()
                self.asm.break_segment()
                self.prev = None
                self.hold = False
                self.monitor.clear()
                if self.cfg["probe"].get("on_connect", True):
                    self._start_probe((0, 1), "connect")
                return True
            except OSError as e:
                self.ev("connect_failed", error=f"{type(e).__name__}: {e}", retry_in_s=round(wait, 3))
                t_end = time.monotonic() + wait
                while time.monotonic() < t_end and not self._should_stop():
                    time.sleep(min(0.1, wait))
                wait = min(float(hi), wait * 2)
        return False

    # ------------------------------------------------------------------------------------ probe
    def _start_probe(self, axes: tuple[int, ...], why: str) -> None:
        self.probe = ReachProbe.from_config(self.cfg["probe"], axes=axes)
        self.probe.start(now_us() / 1000.0)
        self.probe_retry_at = None
        self.n_probes += 1
        self.asm.break_segment()
        self.prev = None
        self.ev("probe_start", axes=list(axes), why=why, n=self.n_probes)

    def _finish_probe(self, t_s: float) -> None:
        p = self.probe
        assert p is not None
        res = p.result
        failed = []
        fb = self.cfg["probe"]["fallback_hi"]
        for a in p.axes:
            if res["status"][a] == "ok":
                self.trust.set_reach(a, int(res["hi"][a]), True, t_s)
            else:
                self.trust.set_reach(a, int(fb[a]), False, t_s)
                failed.append(a)
        self.ev("probe_done", result=res, box=self.trust.box(), failed=failed)
        self.probe = None
        self.monitor.clear()
        self.hold = False
        if failed:
            self.probe_retry_at = t_s + float(self.cfg["probe"]["retry_s"])
            self.probe_retry_axes = tuple(failed)

    # ------------------------------------------------------------------------------------ packets
    def _on_packet(self, t_us: int, o) -> None:
        self.logger.log_packet(t_us, o)
        self.sb.on_packet(t_us, o)
        self._t_now_us = t_us
        if self.learned is not None:
            if self.sb.snapshot_id != self._ll_snap and self.sb._snaps:
                self._ll_snap = self.sb.snapshot_id
                ts_us, sx, sy = self.sb._snaps[-1]
                self.learned.on_snapshot(ts_us / 1000.0, sx, sy)
            self.learned.record(t_us / 1000.0)
        self.tracker.on_packet(t_us, o.gx, o.gy, o.bx, o.by)
        if self.probe is not None:
            self.probe.on_packet(t_us / 1000.0, o.gx, o.gy, o.bx, o.by)
        if self.hold:
            hx, hy = self.hold_cmd
            self.hold_share.add(t_us / 1e6, abs(o.gx - hx) == o.bx and abs(o.gy - hy) == o.by)
        if self.fast is not None:
            self.fast.on_packet(bool(o.ex), bool(o.ey))
        r = self.rew.add(o.ex, o.ey, o.bx, o.by)
        iv = self.iv
        hit = not o.ex and not o.ey
        if self.explore is not None:
            err = None
            if self._last_sent is not None:
                lx, ly = self._lead(t_us)
                err = (self._last_sent[0] - (o.gx + lx) - self.off, self._last_sent[1] - (o.gy + ly) - self.off)
            self.explore.on_packet(t_us / 1e6, hit, err)
        self._pk_times.append(t_us / 1e6)
        if self.backlog_min > 0 and len(self._pk_times) >= 60:
            rate = (len(self._pk_times) - 1) / max(self._pk_times[-1] - self._pk_times[0], 1e-3)
            if not self._backlog and rate < self.backlog_min:
                self._backlog = True
                self.ev("backlog", on=True, pk_s=round(rate, 1))
            elif self._backlog and rate > self.backlog_resume:
                self._backlog = False
                self.ev("backlog", on=False, pk_s=round(rate, 1))
        vxy = self.sb.velocity_px_per_ms()
        sp_now = 1000.0 * float(np.hypot(*vxy))
        if 0 < sp_now < self.pace_max:
            w = self.pace_ema_w
            self._pace_ema = sp_now if np.isnan(self._pace_ema) else w * self._pace_ema + (1.0 - w) * sp_now
        if self.flagfit is not None:
            lost = self.fast is not None and any(self.fast.lost)
            if lost and not self._ff_lost:
                self.flagfit.reset()
            self._ff_lost = lost
            self.flagfit.on_packet(t_us / 1e6, self._last_sent, (o.gx, o.gy), vxy, self.off, bool(o.ex), bool(o.ey))
            if self.flagfit.n_fits != self._ff_fits:
                self._ff_fits = self.flagfit.n_fits
                self._apply_flagfit()
        rx, ry = self.trust.contains(o.gx + self.off, o.gy + self.off)
        iv.n_pk += 1
        iv.n_hit += hit
        if rx and ry:
            iv.n_pk_r += 1
            iv.n_hit_r += hit
        else:
            iv.n_pk_u += 1
            iv.n_hit_u += hit
        iv.d_sum += (abs(o.bx) + abs(o.by)) / 2.0
        iv.r_sum += r

    # ------------------------------------------------------------------------------------ tick
    def _set_mode(self, mode: str) -> None:
        if mode != self.mode:
            if self.mode != "start":
                self._write_metrics()
            self.ev("mode", mode=mode, previous=self.mode, elapsed_s=round(self.elapsed(), 1))
            self.mode = mode

    def _tick(self) -> None:
        t_us = now_us()
        t_s = t_us / 1e6
        self.n_ticks += 1
        for oc in self.tracker.expire(t_us):
            self.trust.observe(oc, t_s)
            self.monitor.observe(t_s, oc.applied)
            self.asm.set_verdict(oc.id, oc.verified, oc.applied)
            if oc.applied:
                self.last_applied = (oc.x, oc.y)
            self.iv.n_dec += 1
            self.iv.n_app += oc.applied
            self.iv.n_ver += oc.verified
        for e in self.trust.drain_events():
            self.ev("trust", **e)
        if not self.sb.ready:
            return
        # ---- reach probe
        if self.probe is None and self.probe_retry_at is not None and t_s >= self.probe_retry_at:
            self._start_probe(self.probe_retry_axes, "retry")
        if self.probe is not None:
            if self.fast is not None:
                self.fast.break_segment()
            self._set_mode("probe")
            self.rew.take()
            x, y, _far = self.probe.command(t_us / 1000.0)
            self._send(x, y)
            if self.probe.done:
                self._finish_probe(t_s)
            self._emit_ready(t_us)
            return
        # ---- responsiveness: HOLD the last applied in-range command while the app is not applying ours
        mo = self.cfg["monitor"]
        if self.hold:
            held_s = t_s - self.hold_since
            if (held_s >= mo["min_hold_s"] and self.hold_share.n() >= 10
                    and self.hold_share.share() >= mo["recover_frac"]):
                self.hold = False
                self.monitor.clear()
                self.ev("hold_end", held_s=round(held_s, 2), share=round(self.hold_share.share(), 3))
            elif held_s >= mo["reprobe_after_s"]:
                self.ev("hold_timeout", held_s=round(held_s, 2), share=round(self.hold_share.share(), 3))
                self.hold = False
                self._start_probe((0, 1), "hold_timeout")
                return
        elif self.monitor.unresponsive(t_s):
            self.hold = True
            self.hold_since = t_s
            self.hold_share.clear()
            base = self.last_applied or tuple(self.cfg["probe"]["safe"])
            hx, hy, _, _ = self.trust.clip(*base)
            self.hold_cmd = (hx, hy)
            self.asm.break_segment()
            self.prev = None
            self.ev("hold_start", applied_frac=round(self.monitor.frac(t_s), 3), cmd=self.hold_cmd)
        # ---- scheduled perturbations (plans/11): blind to the agent; 'C' frames are not applied to our settings
        if self.pert.enabled:
            pa, pevs, pcfgs = self.pert.step(self.schedule_elapsed())
            for e in pevs:
                self.ev(e.pop("kind"), **e)
            for sp, sz, inform in pcfgs:
                self.be.send_config(sp, sz)
                self._apply_speed_click(speed=sp, blocking=False)
                if inform:
                    self._apply_app_setting(sp, sz)
            if pa.kinds != self._pert.kinds or pa.mode != self._pert.mode:
                self._dec_cmd = None  # decide now: a perturbation just started or ended
            self._pert = pa
        sched = self._pert.mode or mode_from_config(self.schedule_elapsed(), self.cfg["schedule"])
        self._set_mode("hold" if self.hold else sched)
        if self.hold:
            self.rew.take()
            if self.fast is not None:
                self.fast.break_segment()
            hx, hy, _, _ = self.trust.clip(*self.hold_cmd)  # never out of the (possibly re-probed) box
            if self.n_ticks % max(1, int(mo["hold_every_ticks"])) == 0:
                self._send(hx, hy)
            self._emit_ready(t_us)
            return
        # ---- decision gate: between decisions re-send the last command (same position: cheap for the app)
        if (self.decide == "snapshot" and self._dec_cmd is not None and self.prev is not None
                and self.mode == self._dec_mode and self.sb.snapshot_id == self._dec_snap
                and t_us - self._dec_t_us < self.decide_max_us):
            o = self._lead_entry()
            every = int(o.get("resend_every", self.resend_every)) if o and not self._backlog else self.resend_every
            if self.n_ticks % max(1, every) == 0:
                cx, cy = self._dec_cmd
                if self._lead_cfg()[2] and self.mode != "echo":
                    if self._lead_cfg()[0] == "learned" and self.learned is not None:
                        # re-query the learned predictor at the resend time: the change of its forecast since the
                        # decision (same snapshot, larger time since it arrived)
                        lx, ly = self._lead(t_us)
                        cx, cy = cx + lx - self._dec_lead[0], cy + ly - self._dec_lead[1]
                    else:
                        # intra-snapshot extrapolation: the green keeps moving between snapshots (~50 ms, up to 30 px
                        # at 600 px/s); advance the resent command along the snapshot velocity by the time since the
                        # decision
                        vx, vy = self.sb.velocity_px_per_ms()
                        dt_ms = (t_us - self._dec_t_us) / 1000.0
                        cx, cy = cx + vx * dt_ms, cy + vy * dt_ms
                x, y, _, _ = self.trust.clip(cx, cy)
                self._send(x, y)
            self._emit_ready(t_us)
            return
        # ---- control step
        ctx = self.fast.context(self.sb.S) if (self.fast is not None and self.sb.adapt_features) else None
        s = self.sb.build(t_us, self.monitor.frac(t_s), self.trust.box(), ctx)
        r = self.rew.take()
        if self.prev is not None:
            p = self.prev
            self.asm.push(Step(p.obs, p.act, r, s, p.cmd_id, p.t_us, p.mode, p.unreachable))
        if self.mode == "echo":
            a = np.zeros(2, np.float32)
        else:
            if self.explore is not None and self.mode == "train":
                self._k_last = self.explore.k(t_s)
                a = self.policy(s, False, self.rng, noise_scale=self._k_last,
                                max_std=self.explore.max_noise_px() / self._a_eff())
            else:
                a = self.policy(s, self.mode != "train", self.rng)
        gx, gy = self.sb.green
        rx, ry = self.trust.contains(gx + self.off, gy + self.off)
        pa = self._pert
        if pa.delay_ms > 0:  # act on an older snapshot
            gx, gy = self.sb.green_before(t_us - int(pa.delay_ms * 1000))
        nx, ny = self.pert.noise(pa.sigma)
        a_eff = self._a_eff()
        self._a_eff_last = a_eff
        fo = (0.0, 0.0)  # fast adaptive offset (+ search sweep on a lost axis); off in echo (the control)
        if self.fast is not None:
            if self.mode == "echo":
                self.fast.break_segment()
            else:
                f = self.fast.c + self.fast.sweep(t_s)
                fo = (float(f[0]), float(f[1]))
                self.fast.decide((fo[0] + float(a[0]) * a_eff, fo[1] + float(a[1]) * a_eff))
        lx, ly = self._lead(t_us) if self.mode != "echo" else (0.0, 0.0)  # echo stays plain copying (the control)
        self._dec_lead = (lx, ly)
        tx = gx + self.off + lx + float(a[0]) * a_eff + fo[0] + pa.dx + nx
        ty = gy + self.off + ly + float(a[1]) * a_eff + fo[1] + pa.dy + ny
        x, y, _edge, _clipped = self.trust.clip(tx, ty)
        t_send, xs, ys = self._send(x, y)
        cmd = self.tracker.register(t_send, xs, ys)
        self._dec_snap, self._dec_t_us, self._dec_cmd, self._dec_mode = self.sb.snapshot_id, t_us, (xs, ys), self.mode
        self.n_decisions += 1
        self.sb.on_command(t_send, xs, ys)
        unreachable = not (rx and ry)
        self.prev = _Prev(s, np.asarray(a, np.float32), cmd.id, t_send, MODE_CODE[self.mode], unreachable)
        self.iv.acts.append(np.asarray(a, np.float32))
        self.iv.n_unreach_steps += unreachable
        self._emit_ready(t_us)

    def _a_eff(self) -> float:
        """Executed range of the SAC residual (px). With action.tol_scale > 0 it shrinks with the tolerance:
        min(a_max, tol_scale x 2T), 2T known (informed) or estimated from hits (blind). At speed 500 (2T 4 px) the
        full +-40 px range let the policy's state-to-state variation (+-2-3 px) exceed the tolerance."""
        k = float(self.cfg["action"].get("tol_scale", 0.0) or 0.0)
        if k <= 0:
            return self.a_max
        tol = self.explore.tolerance_px() if self.explore is not None else self.two_T
        return float(max(1.0, min(self.a_max, k * tol)))

    def _lead_entry(self) -> dict | None:
        """The active lead override: a `lead` perturbation block (experiments) or the speed schedule entry."""
        o = self._pert.lead if self._pert is not None else None
        if o:
            return o
        if not self.lead_schedule:
            return None
        if self.lead_schedule_by == "pace":  # blind: the green's measured pace stands in for the unknown setting
            # an entry applies when the pace is at least its min_pace_px_s and, if it is marked `tight`, the flag
            # fit says the tolerance is tight (see _apply_flagfit). The pace alone cannot tell speed 400 from 500
            # (EMA 41-59 px/s at 500 vs median 57 at 400; b500 runs 29 Sep picked the two-point lead at 500/70);
            # the tolerance can
            pace = self._pace_ema
            for e in self.lead_schedule:
                if not (np.isnan(pace) or pace >= float(e.get("min_pace_px_s", 0.0))):
                    continue
                if e.get("tight") and not self._tight:
                    continue
                return e
            return self.lead_schedule[-1]
        sp = float(self.cfg["app"]["speed"])
        for e in self.lead_schedule:
            if sp <= float(e.get("max_speed", 1e9)):
                return e
        return self.lead_schedule[-1]

    def _lead_cfg(self) -> tuple[str, float, bool]:
        """(method, tau_ms, continuous) from the override / schedule / config; tau from the flag fit if applied."""
        e = self._lead_entry()
        method = str(e.get("method", self.lead_method)) if e else self.lead_method
        tau = float(e.get("tau_ms", self.lead_tau_ms)) if e else self.lead_tau_ms
        cont = bool(e.get("continuous", False)) if e else self.lead_continuous
        if self._backlog and not (self._pert is not None and self._pert.lead):
            cont = False
        if (self.flagfit is not None and self.ff_apply["apply_tau"] and np.isfinite(self.flagfit.tau_ms)
                and not (self._pert is not None and self._pert.lead)):
            tau = float(np.clip(self.flagfit.tau_ms, *self.ff_tau_clip))
        return method, tau, cont

    def _apply_flagfit(self) -> None:
        """Use the flag fit's accepted per-axis estimates: extra offset -> fast offset layer, tolerance -> cap."""
        ff = self.flagfit
        for ax in (0, 1):
            if not ff.accepted[ax]:
                continue
            if self.ff_apply["apply_offset"] and self.fast is not None and not self.fast.lost[ax]:
                self.fast.c[ax] = float(np.clip(ff.c[ax], -self.fast.max_px, self.fast.max_px))
        # tight-tolerance regime (speed ~500), latched: entered when a fit with misses (edges observed) gives
        # <= tight_tol_px, left when the estimate exceeds 1.25x that. All-hit windows only give a lower bound, which
        # at speeds 300-400 often reads < 8 px, so they cannot enter it; they cannot leave it either unless W grows
        w_raw = ff.tolerance_px()
        lost = self.fast is not None and any(self.fast.lost)
        pace = self._pace_ema if np.isfinite(self._pace_ema) else 0.0
        if (any(ff.accepted) and np.isfinite(w_raw) and w_raw <= self.ff_tight_px and not lost
                and pace < self.ff_tight_max_pace):
            self._tight_count += 1
            if self._tight_count >= self.ff_tight_n:
                self._tight = True
        else:  # consecutive qualifying fits only
            self._tight_count = 0
        if self._tight and (not np.isfinite(w_raw) or w_raw > self.ff_tight_exit * self.ff_tight_px or lost
                            or pace > self.ff_tight_exit_pace):
            self._tight = False
            self._tight_count = 0
        w = self._ff_tol()
        if self.ff_apply["apply_tol"] and self.explore is not None and np.isfinite(w):
            self.explore.known_tol_px = float(np.clip(w, *self.ff_tol_clip))
        if self.ff_apply["feed_state"]:
            # blind: the policy's size / speed inputs and the reward's 2T otherwise stay at the last informed
            # setting (at 500/50 the policy was told 200/50). Speed from the green pace (~24000 / speed px/s),
            # size from the total offset (round(0.56 size) - 20), 2T from the flag fit.
            if np.isfinite(self._pace_ema) and self._pace_ema > 0:
                self.sb.speed = float(np.clip(speed_from_pace(self._pace_ema), SPEED_MIN, SPEED_MAX))
            # size from the offset actually applied: the fast layer's c (set from the fit when it is accepted, and
            # still re-centred on the hits when it is not). The fit's own c freezes in all-hit windows at whatever the
            # last transition left (b500_v3 29 Sep: size fed as 10 at 200/50 after 500/30)
            c_used = self.fast.c if self.fast is not None else (ff.c if all(ff.accepted) else None)
            if c_used is not None:
                tot = self.off + float(np.mean(c_used))
                self.sb.size = float(np.clip(size_from_offset(tot), SIZE_MIN, SIZE_MAX))
            if all(ff.accepted) and np.isfinite(w) and self._tight:
                # tight tolerance: invert 2T = 2 (0.1 size + 56 (1 - (speed - 100) / 400)) / 2.5 for the speed,
                # far sharper there than the pace (d2T/dspeed = 0.11 px per unit)
                self.sb.speed = float(np.clip(speed_from_tolerance(w, self.sb.size), SPEED_MIN, SPEED_MAX))
            if np.isfinite(w):
                self.rew.two_T = float(np.clip(w, *self.ff_tol_clip))

    def _ff_tol(self) -> float:
        """The flag fit's tolerance, calibrated: small estimates are shrunk by tol_calib_factor. The fit sees the hit
        band through the lead's prediction error, which widens it by a few px: at speed 500 by ~1.5x (informed runs
        29 Sep, W/2T median 1.46); at wide tolerances the error is negligible."""
        w = self.flagfit.tolerance_px()
        if np.isfinite(w) and w < self.ff_calib_below_px:
            w *= self.ff_calib_factor
        return w

    def _lead(self, t_us: int | None = None) -> tuple[float, float]:
        """Feed-forward lead (px) relative to the newest snapshot: snapshot velocity x tau (twopoint), a quadratic
        over the kept snapshots tau ahead (poly2), or the learned predictor H ms after t_us (learned; falls back to
        poly2 with tau while its history is short)."""
        method, tau_ms, _ = self._lead_cfg()
        if method == "learned" and self.learned is not None:
            e = self._lead_entry() or {}
            p = self.learned.predict((self._t_now_us if t_us is None else t_us) / 1000.0,
                                     float(e.get("h_ms", self.learned.h_ms)))
            if p is not None:
                return p
            method = "poly2"
        if tau_ms <= 0:
            return 0.0, 0.0
        if method == "poly2":
            snaps = list(self.sb._snaps)
            if len(snaps) >= self.poly_min_snaps:  # least-squares quadratic over the kept snapshots, tau ahead
                t = (np.array([s[0] for s in snaps], float) - snaps[-1][0]) / 1000.0  # ms, newest at 0
                if t[0] > -self.poly_max_age_ms:  # a gap in the history: fall back to the two-point velocity
                    g = np.array([[s[1], s[2]] for s in snaps], float)
                    A = np.stack([np.ones_like(t), t, t * t], 1)
                    coef, *_ = np.linalg.lstsq(A, g, rcond=None)
                    tau = tau_ms
                    pred = coef[0] + coef[1] * tau + coef[2] * tau * tau
                    return float(pred[0] - g[-1, 0]), float(pred[1] - g[-1, 1])
        vx, vy = self.sb.velocity_px_per_ms()
        return vx * tau_ms, vy * tau_ms

    def _emit_ready(self, t_us: int) -> None:
        trs = self.asm.pop_ready(t_us)
        if trs:
            self.shards.add(trs)
            self.iv.n_stored += len(trs)
            self.iv.n_stored_ver += sum(t["verified"] for t in trs)

    # ------------------------------------------------------------------------------------ housekeeping
    def _should_stop(self) -> bool:
        if self.seconds is not None and self.elapsed() >= self.seconds:
            return True
        now = time.monotonic()
        if now - self._t_stop >= 0.5:
            self._t_stop = now
            self._stop_flag = stop_requested(self.run_dir)
        return getattr(self, "_stop_flag", False)

    def _housekeeping(self) -> None:
        now = time.monotonic()
        ac = self.cfg["actor"]
        if now - self._t_shard >= ac["shard_every_s"]:
            self._t_shard = now
            try:
                self.shards.flush()
            except OSError as e:
                self._log_exc("shard", e)
        if now - self._t_weights >= ac["weights_poll_s"]:
            self._t_weights = now
            self._maybe_reload()
        if now - self._t_metrics >= ac["metrics_every_s"]:
            self._write_metrics()
        if now - self._t_status >= ac["status_every_s"]:
            self._t_status = now
            self._write_status()
        if now - self._t_awake >= 60.0:
            self._t_awake = now
            keep_awake()
        self.logger.maybe_rotate({"trust": self.trust.diagnostics()})

    def _maybe_reload(self) -> None:
        try:
            m = self.weights_path.stat().st_mtime_ns
        except OSError:
            return
        if m == self._weights_mtime:
            return
        try:
            pol = load_weights(self.weights_path, self.activation)
        except Exception as e:  # noqa: BLE001 - a partially visible / locked file: try again next poll
            self._log_exc("weights", e)
            return
        if pol.mean.shape[0] != self.obs_dim:
            self.ev("weights_mismatch", obs_dim=int(pol.mean.shape[0]), expected=self.obs_dim)
            self._weights_mtime = m
            return
        self._weights_mtime = m
        self.policy = pol
        self.n_weight_loads += 1

    def _write_metrics(self) -> None:
        iv = self.iv
        now = time.monotonic()
        dt = max(now - iv.t0, 1e-6)
        acts = np.stack(iv.acts) if iv.acts else np.zeros((0, 2), np.float32)
        lag = np.asarray(self.tick_lag) if self.tick_lag else np.zeros(1)
        tr = self.trust.diagnostics()

        def pct(a: float, b: float) -> float:
            return 100.0 * a / b if b else float("nan")

        row = {
            "wall": time.strftime("%Y-%m-%dT%H:%M:%S"), "elapsed_s": round(self.elapsed(), 2),
            "perturb": "+".join(self._pert.kinds) or "none",
            "fast_cx": float(self.fast.c[0]) if self.fast is not None else 0.0,
            "fast_cy": float(self.fast.c[1]) if self.fast is not None else 0.0,
            "fast_lost": (int(self.fast.lost[0]) + 2 * int(self.fast.lost[1])) if self.fast is not None else 0,
            "lead_tau_ms": self._lead_cfg()[1],
            "lead_method": self._lead_cfg()[0] + ("+cont" if self._lead_cfg()[2] else ""),
            "a_max_eff": self._a_eff_last,
            "ff_c_x": float(self.flagfit.c[0]) if self.flagfit is not None else float("nan"),
            "ff_c_y": float(self.flagfit.c[1]) if self.flagfit is not None else float("nan"),
            "ff_W": self.flagfit.tolerance_px() if self.flagfit is not None else float("nan"),
            "ff_tau_ms": float(self.flagfit.tau_ms) if self.flagfit is not None else float("nan"),
            "pace_px_s": self._pace_ema,
            "ff_tight": int(self._tight),
            **(self.learned.diagnostics() if self.learned is not None else {}),
            "backlog": int(self._backlog),
            "state_speed": float(self.sb.speed), "state_size": float(self.sb.size), "rew_two_T": float(self.rew.two_T),
            "explore_k": self._k_last if self.explore is not None else 1.0,
            "explore_rearms": self.explore.n_rearms if self.explore is not None else 0,
            "tol_est_px": self.explore.tolerance_px() if self.explore is not None else float("nan"),
            "interval_s": round(dt, 2), "mode": self.mode, "packets_per_s": iv.n_pk / dt, "cmds_per_s": iv.n_cmd / dt,
            "applied_pct": pct(iv.n_app, iv.n_dec), "verified_cmd_pct": pct(iv.n_ver, iv.n_dec),
            "hit_pct": pct(iv.n_hit, iv.n_pk), "hit_pct_reach": pct(iv.n_hit_r, iv.n_pk_r),
            "hit_pct_unreach": pct(iv.n_hit_u, iv.n_pk_u), "unreach_pct": pct(iv.n_pk_u, iv.n_pk),
            "packets": iv.n_pk, "packets_reach": iv.n_pk_r,
            "mean_abs_d": iv.d_sum / iv.n_pk if iv.n_pk else float("nan"),
            "mean_reward": iv.r_sum / iv.n_pk if iv.n_pk else float("nan"),
            "x_hi": tr["x_hi"], "y_hi": tr["y_hi"], "reach_x": tr["reach_x"], "reach_y": tr["reach_y"],
            "reach_probed": int(tr["reach_probed_x"]) + 2 * int(tr["reach_probed_y"]),
            "clipped_pct": tr["clipped_pct"], "weights_version": self.policy.version,
            "stored": iv.n_stored, "verified_pct": pct(iv.n_stored_ver, iv.n_stored),
            "unreach_step_pct": pct(iv.n_unreach_steps, len(iv.acts)),
            "a_mean_x": float(acts[:, 0].mean()) if len(acts) else float("nan"),
            "a_mean_y": float(acts[:, 1].mean()) if len(acts) else float("nan"),
            "a_std_x": float(acts[:, 0].std()) if len(acts) else float("nan"),
            "a_std_y": float(acts[:, 1].std()) if len(acts) else float("nan"),
            "tick_lag_p99_ms": float(np.percentile(lag, 99)), "late_ticks": iv.late_ticks,
            "reconnects": self.n_reconnects, "exceptions": self.n_exceptions, "probes": self.n_probes,
        }
        try:
            self.metrics.append(row)
        except OSError as e:
            self._log_exc("metrics", e)
        self.last_metrics = row
        self.iv = _Interval()
        self.tick_lag.clear()
        self._t_metrics = now

    def _write_status(self) -> None:
        st = {
            "pid": os.getpid(), "wall": time.strftime("%Y-%m-%dT%H:%M:%S"), "elapsed_s": round(self.elapsed(), 1),
            "mode": self.mode, "connected": self.be.connected, "weights_version": self.policy.version,
            "weight_loads": self.n_weight_loads, "packets": self.be.packets, "commands": self.be.commands_sent,
            "reconnects": self.n_reconnects, "exceptions": self.n_exceptions, "ticks": self.n_ticks,
            "shards": self.shards.seq, "transitions": self.shards.n_written, "verified": self.shards.n_verified,
            "trust": self.trust.diagnostics(), "hold": self.hold, "probes": self.n_probes, "obs_dim": self.obs_dim,
            "last_metrics": getattr(self, "last_metrics", None),
        }
        try:
            atomic_write_json(self.run_dir / "actor_status.json", st)
        except OSError as e:
            self._log_exc("status", e)

    # ------------------------------------------------------------------------------------ main loop
    def run(self) -> int:
        keep_awake()
        enable_high_res_timer()
        ac = self.cfg["actor"]
        tuned = tune_process(ac.get("priority"), mask(ac.get("affinity")))
        self.ev("clock", perf_us=now_us(), sched_s=round(self.schedule_elapsed(), 6))  # packets <-> schedule clock
        self.ev("actor_start", pid=os.getpid(), obs_dim=self.obs_dim, tuned=tuned, two_T=self.two_T, off=self.off,
                host=self.host, port=self.port)
        self._maybe_reload()
        next_tick = time.perf_counter()
        try:
            while not self._should_stop():
                try:
                    if not self.be.connected:
                        if not self._connect():
                            break
                        next_tick = time.perf_counter()
                        continue
                    now = time.perf_counter()
                    if now < next_tick:
                        for t_us, o in self.be.recv_all(next_tick - now):
                            self._on_packet(t_us, o)
                        continue
                    self.tick_lag.append((now - next_tick) * 1000.0)
                    self._tick()
                    next_tick += self.tick_s
                    now = time.perf_counter()
                    if next_tick < now:
                        self.iv.late_ticks += 1
                        next_tick = now + self.tick_s * 0.5
                    self._housekeeping()
                except ConnectionError as e:
                    self.ev("disconnected", error=f"{type(e).__name__}: {e}")
                    self.be.close()
                    self.asm.break_segment()
                    self.prev = None
                except Exception as e:  # noqa: BLE001 - never let one bad iteration kill the loop
                    self._log_exc("loop", e)
                    if not self.be.connected:
                        continue
        except KeyboardInterrupt:
            self.ev("interrupted")
        finally:
            self._shutdown()
        return 0

    def _shutdown(self) -> None:
        try:
            for oc in self.tracker.flush():
                self.asm.set_verdict(oc.id, oc.verified, oc.applied)
            trs = self.asm.flush()
            self.shards.add(trs)
            self.shards.flush()
        except Exception as e:  # noqa: BLE001
            self._log_exc("shutdown_shards", e)
        try:
            self._write_metrics()
            self._write_status()
        except Exception as e:  # noqa: BLE001
            self._log_exc("shutdown_metrics", e)
        try:
            self.logger.close({"trust": self.trust.diagnostics(), "backend_stats": self.be.stats()})
        except Exception as e:  # noqa: BLE001
            self._log_exc("shutdown_log", e)
        self.be.close()
        self.ev("actor_stop", ticks=self.n_ticks, transitions=self.shards.n_written)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="online SAC actor (real-time loop)")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config", default=None, help="default: <run-dir>/config.yaml, else configs/online_sac.yaml")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=None)
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)
    cfg_path = a.config or (run_dir / "config.yaml" if (run_dir / "config.yaml").exists() else None)
    cfg = load_config(cfg_path)
    import torch

    torch.set_num_threads(1)
    return Actor(cfg, run_dir, a.host, a.port, a.seconds).run()


if __name__ == "__main__":
    sys.exit(main())

