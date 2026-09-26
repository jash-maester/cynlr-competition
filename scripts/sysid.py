"""System identification of the real app (plans/08-windows-bringup.md, re/SPEC.md §7): the day-one script.

    uv run python scripts/sysid.py all --host 127.0.0.1 --port 6102 --log runs/sysid           # ≈ 8 min
    uv run python scripts/sysid.py passive --seconds 300 --log runs/sysid
    uv run python scripts/sysid.py step --steps 40 --log runs/sysid
    uv run python scripts/sysid.py idle --log runs/sysid
    uv run python scripts/sysid.py tolerance|rate|cspeed --log runs/sysid            # TODO stubs (log only)
    uv run python scripts/sysid.py all --backend stub --profile nominal --seconds 10  # dry run on the stub

Every experiment logs its session (packets + commands parquet + meta.json) to ``<log>/<experiment>/`` with
``SessionLogger`` and prints a summary (``summary.json`` next to the log).  Implemented for real: ``passive``
(no commands: packet period, snapshot refresh, green extremes, flag statistics), ``step`` (hold the blue,
jump it, hold: command → effect delay distribution and which bytes-8-15 reading the app uses) and ``idle``
(stop sending for > 30 ms: does the blue jump to (0,0)?).  ``tolerance`` (offsets at each size → box shape),
``rate`` (0.5× / 1× / 2× sends → backlog) and ``cspeed`` ('C' speed mid-path → does N change?) only run
their send schedule and log; their analyses are TODO and say so.  ``scripts/fit_profile.py`` turns the logs
into the ``windows`` profile.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from fit_profile import analyse_idle, analyse_packets, analyse_step

from chase.envs.backends.tcp import TcpBackend
from chase.logging import SessionLogger, read_session
from chase.platform_timing import enable_high_res_timer, tune_process

EXPERIMENTS = ("passive", "step", "idle", "tolerance", "rate", "cspeed")


def now_us() -> int:
    return time.perf_counter_ns() // 1000


def _pane() -> tuple[int, int, int]:
    try:
        import yaml

        g = yaml.safe_load((ROOT / "configs" / "spec.yaml").read_text())["geometry"]
        return int(g["pane_w"]["value"]), int(g["pane_h"]["value"]), int(g["clamp_margin"]["value"])
    except Exception:  # noqa: BLE001
        return 1520, 1170, 28


class Session:
    """One logged experiment on an open backend: an event loop with an optional send schedule.

    ``schedule(t_us)`` is called whenever the loop wakes (packet or timer) and returns the (x, y) to send now
    or None; the loop blocks in select() until the next packet or ``tick_ms`` (never a sleeping poll)."""

    def __init__(self, backend: TcpBackend, out_dir: Path, meta: dict, recv_timeout_s: float = 0.05) -> None:
        self.backend = backend
        self.out_dir = out_dir
        self.logger = SessionLogger(out_dir, meta=meta)
        self.recv_timeout_s = recv_timeout_s
        self.n_packets = 0
        self.n_sent = 0
        self.last_obs = None

    def send(self, x: int, y: int) -> None:
        t = now_us()
        xs, ys = self.backend.send_position(int(x), int(y))
        self.logger.log_command(t, "P", xs, ys)
        self.n_sent += 1

    def send_config(self, speed: int, size: float) -> None:
        self.backend.send_config(int(speed), float(size))
        self.logger.log_command(now_us(), "C", speed, size)

    def run(self, seconds: float, schedule=None, tick_ms: float | None = None) -> None:
        t_end = now_us() + round(seconds * 1e6)
        t_next = now_us()
        tick_us = None if tick_ms is None else max(1, round(tick_ms * 1000))
        while True:
            now = now_us()
            if now >= t_end:
                break
            timeout = self.recv_timeout_s
            if tick_us is not None:
                timeout = min(timeout, max(0, t_next - now) / 1e6)
            r = self.backend.recv_latest(timeout)
            now = now_us()
            if r is not None:
                t_arr, obs = r
                self.last_obs = obs
                self.n_packets += 1
                self.logger.log_packet(t_arr, obs)
            if schedule is not None and (tick_us is None or now >= t_next):
                xy = schedule(now)
                if xy is not None:
                    self.send(*xy)
                if tick_us is not None:
                    t_next += tick_us
                    if t_next <= now:
                        t_next = now + tick_us

    def close(self, **meta) -> Path:
        st = self.backend.stats()
        self.logger.set_meta(stats=st, obs_mode=self.backend.obs_mode, n_sent=self.n_sent, **meta)
        return self.logger.close()


def _summary(out_dir: Path, summary: dict) -> dict:
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))
    return summary


# ---- experiments ---------------------------------------------------------------------------------------------------
def exp_passive(backend: TcpBackend, out: Path, a) -> dict:
    """No commands at all for --seconds (default 300 s): T_tx, snapshot refresh, green extremes, flags.
    The app's 30 ms idle event fires throughout (SPEC §4) — that is part of what is being measured."""
    s = Session(backend, out / "passive", {"experiment": "passive", "seconds": a.seconds})
    s.run(a.seconds)
    s.close()
    sess = read_session(out / "passive")
    return _summary(out / "passive", {"experiment": "passive", **analyse_packets(sess.packets)})


def exp_step(backend: TcpBackend, out: Path, a) -> dict:
    """Hold the blue at A (one command per --hold-ms so the idle event never fires), jump to B, hold, back to A …
    for --steps jumps: the command → effect delay distribution and the bytes-8-15 semantics."""
    W, H, _M = _pane()
    A = (W // 2, H // 2)
    B = (A[0] + a.step_px, A[1] + a.step_px // 2)
    s = Session(backend, out / "step", {"experiment": "step", "A": A, "B": B, "steps": a.steps,
                                        "hold_ms": a.hold_ms, "dwell_ms": a.dwell_ms})
    s.send_config(a.speed, a.size)
    state = {"target": A, "t_switch": now_us() + 1_000_000, "k": 0}

    def schedule(t):
        if t >= state["t_switch"] and state["k"] < a.steps:
            state["target"] = B if state["target"] == A else A
            state["t_switch"] = t + a.dwell_ms * 1000
            state["k"] += 1
        return state["target"]

    s.run(1.0 + a.steps * a.dwell_ms / 1000.0 + 0.5, schedule, tick_ms=a.hold_ms)
    s.close()
    sess = read_session(out / "step")
    r = analyse_step(sess.packets, sess.commands)
    return _summary(out / "step", {"experiment": "step", **r, "packets": analyse_packets(sess.packets)})


def exp_idle(backend: TcpBackend, out: Path, a) -> dict:
    """Stream the centre for 1 s, stay silent for --silence-ms, repeat --repeats times: idle-jump behaviour."""
    W, H, _M = _pane()
    A = (W // 2, H // 2)
    s = Session(backend, out / "idle", {"experiment": "idle", "silence_ms": a.silence_ms, "repeats": a.repeats})
    s.send_config(a.speed, a.size)
    period = 1_000_000 + a.silence_ms * 1000
    t0 = now_us()

    def schedule(t):
        return A if (t - t0) % period < 1_000_000 else None

    s.run(a.repeats * period / 1e6 + 0.2, schedule, tick_ms=a.hold_ms)
    s.close()
    sess = read_session(out / "idle")
    return _summary(out / "idle", {"experiment": "idle", **analyse_idle(sess.packets, sess.commands, a.silence_ms)})


def exp_tolerance(backend: TcpBackend, out: Path, a) -> dict:
    """TODO: sweep blue offsets around the green at each size (10 / 50 / 100 %) and read the flags → box
    half-width per axis vs SPEC §3 (2T), edge strictness ('>' vs '>=').  Today: hold the centre and log."""
    W, H, _M = _pane()
    s = Session(backend, out / "tolerance", {"experiment": "tolerance", "todo": True})
    s.send_config(a.speed, a.size)
    s.run(5.0, lambda t: (W // 2, H // 2), tick_ms=a.hold_ms)
    s.close()
    return _summary(out / "tolerance", {"experiment": "tolerance", "todo": "offset sweep + flag readout not implemented",
                                        "n_packets": s.n_packets, "n_sent": s.n_sent})


def exp_rate(backend: TcpBackend, out: Path, a) -> dict:
    """Send the centre at 0.5× / 1× / 2× the packet rate (5 s each; the delay growth at 2× gives the RX
    floor).  The schedule and log are real; the backlog analysis is TODO (see fit_profile.py)."""
    W, H, _M = _pane()
    A = (W // 2, H // 2)
    s = Session(backend, out / "rate", {"experiment": "rate", "periods_ms": [13.0, 6.5, 3.25]})
    s.send_config(a.speed, a.size)
    for period in (13.0, 6.5, 3.25):
        s.run(5.0, lambda t: A, tick_ms=period)
    s.close()
    sess = read_session(out / "rate")
    return _summary(out / "rate", {"experiment": "rate", "todo": "backlog growth per phase not analysed",
                                   "step_delay_all_phases": analyse_step(sess.packets, sess.commands),
                                   "n_packets": s.n_packets, "n_sent": s.n_sent})


def exp_cspeed(backend: TcpBackend, out: Path, a) -> dict:
    """TODO: does a TCP 'C' speed change regenerate the path (N) or only the tolerance (SPEC §2 ❗)?  Today:
    send C speed 100, log 8 s, send C speed 500, log 8 s (holding the centre); the path-length analysis
    (samples between junctions before / after) is not implemented."""
    W, H, _M = _pane()
    s = Session(backend, out / "cspeed", {"experiment": "cspeed", "todo": True})
    s.send_config(100, a.size)
    s.run(8.0, lambda t: (W // 2, H // 2), tick_ms=a.hold_ms)
    s.send_config(500, a.size)
    s.run(8.0, lambda t: (W // 2, H // 2), tick_ms=a.hold_ms)
    s.close()
    return _summary(out / "cspeed", {"experiment": "cspeed", "todo": "junction spacing before/after not analysed",
                                     "n_packets": s.n_packets, "n_sent": s.n_sent})


RUNNERS = {"passive": exp_passive, "step": exp_step, "idle": exp_idle, "tolerance": exp_tolerance,
           "rate": exp_rate, "cspeed": exp_cspeed}


def main(argv: list[str] | None = None) -> int:
    enable_high_res_timer()  # Windows: timestamps / waits at 1 ms, not ~15.6 ms
    tune_process()  # Windows: optional priority / affinity from CHASE_PRIORITY / CHASE_AFFINITY
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("experiment", choices=EXPERIMENTS + ("all",))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6102)
    ap.add_argument("--backend", choices=["tcp", "stub"], default="tcp")
    ap.add_argument("--profile", default="nominal", help="stub: twin profile")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log", default="runs/sysid")
    ap.add_argument("--seconds", type=float, default=300.0, help="passive: duration")
    ap.add_argument("--speed", type=int, default=200)
    ap.add_argument("--size", type=float, default=50.0)
    ap.add_argument("--steps", type=int, default=40, help="step: number of jumps")
    ap.add_argument("--step-px", type=int, default=200)
    ap.add_argument("--dwell-ms", type=float, default=400.0, help="step: hold time per level")
    ap.add_argument("--hold-ms", type=float, default=10.0, help="send period while holding")
    ap.add_argument("--silence-ms", type=float, default=200.0, help="idle: silent gap")
    ap.add_argument("--repeats", type=int, default=5, help="idle: number of gaps")
    a = ap.parse_args(argv)

    stub = None
    if a.backend == "stub":
        from chase.sim.server import StubServerThread, make_twin

        stub = StubServerThread(make_twin(a.profile, a.seed), "127.0.0.1", 0).start()
        a.host, a.port = stub.host, stub.port
        print(f"stub server on {a.host}:{a.port} ({type(stub.twin).__name__})")
    out = Path(a.log)
    out.mkdir(parents=True, exist_ok=True)
    names = list(EXPERIMENTS) if a.experiment == "all" else [a.experiment]
    results = {}
    try:
        for name in names:
            print(f"\n=== {name} ===")
            backend = TcpBackend(a.host, a.port)
            backend.connect()
            try:
                results[name] = RUNNERS[name](backend, out, a)
            finally:
                backend.close()
    finally:
        if stub is not None:
            stub.stop()
    (out / "sysid_summary.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(f"\nlogs + summaries under {out}; next: uv run python scripts/fit_profile.py --log {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
