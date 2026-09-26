"""Supervisor of the online SAC agent: spawns the ACTOR and the LEARNER as separate processes, restarts a child that
exits unexpectedly (max 20 restarts per child), stops everything after --hours and writes heartbeat.json every 10 s.

    uv run python scripts/online_run.py --hours 10                          # against the app on 127.0.0.1:6102
    uv run python scripts/online_run.py --hours 0.25 --port 6202 --run stub15 --set schedule.eval_every_min=3

Layout of runs/online/<run>/: config.yaml (resolved), heartbeat.json, actor_status.json, learner_status.json,
metrics.csv, learner_metrics.csv, events.jsonl, learner_events.jsonl, weights.pt, shards/, ckpt/, log/ (hourly
packet/command parquet + actor.out / learner.out). Stop early: create the file STOP in the run dir, or Ctrl+C.
Windows: children are plain subprocesses (no fork), in their own process group so Ctrl+C reaches only the
supervisor, which then stops them through the STOP file.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml

from chase.online.common import (
    STOP_FILE,
    atomic_write_json,
    atomic_write_text,
    keep_awake,
    load_config,
    parse_overrides,
    read_json,
)


class Child:
    def __init__(self, name: str, module: str, run_dir: Path, extra: list[str]) -> None:
        self.name = name
        self.module = module
        self.run_dir = run_dir
        self.extra = extra
        self.proc: subprocess.Popen | None = None
        self.restarts = 0
        self.starts = 0
        self.last_exit: int | None = None
        self.gave_up = False
        self._out = None

    def start(self) -> None:
        log_dir = self.run_dir / "log"
        log_dir.mkdir(parents=True, exist_ok=True)
        self._out = open(log_dir / f"{self.name}.out", "a", encoding="utf-8")  # noqa: SIM115 - child's stdout
        self._out.write(f"\n==== start {self.name} {time.strftime('%Y-%m-%dT%H:%M:%S')} ====\n")
        self._out.flush()
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        cmd = [sys.executable, "-m", self.module, "--run-dir", str(self.run_dir), *self.extra]
        self.proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=self._out, stderr=subprocess.STDOUT,
                                     creationflags=flags)
        self.starts += 1

    def poll(self) -> int | None:
        return None if self.proc is None else self.proc.poll()

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def close_log(self) -> None:
        if self._out is not None:
            try:
                self._out.close()
            except OSError:
                pass
            self._out = None

    def status(self) -> dict:
        return {"pid": None if self.proc is None else self.proc.pid, "alive": self.alive, "starts": self.starts,
                "restarts": self.restarts, "last_exit": self.last_exit, "gave_up": self.gave_up}


def run_supervisor(run_dir: Path, cfg: dict, hours: float, host: str | None = None, port: int | None = None,
                   log=print) -> dict:
    sv = cfg["supervisor"]
    run_dir.mkdir(parents=True, exist_ok=True)
    stop = run_dir / STOP_FILE
    if stop.exists():
        stop.unlink()
    cfg = {**cfg, "run": {**cfg.get("run", {}), "start_epoch": time.time()}}  # schedule clock survives restarts
    atomic_write_text(run_dir / "config.yaml", yaml.safe_dump(cfg, sort_keys=False))
    keep_awake()
    actor_extra: list[str] = []
    if host:
        actor_extra += ["--host", host]
    if port:
        actor_extra += ["--port", str(int(port))]
    children = [Child("actor", "chase.online.actor", run_dir, actor_extra),
                Child("learner", "chase.online.learner", run_dir, [])]
    t0 = time.monotonic()
    t_end = t0 + hours * 3600.0
    status = "running"
    restart_at: dict[str, float] = {}
    for c in children:
        c.start()
    log(f"[online_run] run dir {run_dir}; actor pid {children[0].proc.pid}, learner pid {children[1].proc.pid}; "
        f"stops in {hours:.3f} h")

    def heartbeat(st: str) -> None:
        hb = {"wall": time.strftime("%Y-%m-%dT%H:%M:%S"), "elapsed_s": round(time.monotonic() - t0, 1),
              "remaining_s": round(max(0.0, t_end - time.monotonic()), 1), "status": st, "supervisor_pid": os.getpid(),
              "children": {c.name: c.status() for c in children},
              "actor": read_json(run_dir / "actor_status.json"), "learner": read_json(run_dir / "learner_status.json")}
        try:
            atomic_write_json(run_dir / "heartbeat.json", hb)
        except OSError as e:
            log(f"[online_run] heartbeat write failed: {e}")

    t_hb = 0.0
    try:
        while time.monotonic() < t_end and not stop.exists():
            now = time.monotonic()
            for c in children:
                if c.gave_up:
                    continue
                rc = c.poll()
                if rc is None:
                    continue
                if c.name not in restart_at:
                    c.last_exit = rc
                    c.close_log()
                    if c.restarts >= int(sv["max_restarts"]):
                        c.gave_up = True
                        log(f"[online_run] {c.name} exited ({rc}); restart limit reached")
                        continue
                    restart_at[c.name] = now + float(sv["restart_backoff_s"])
                    log(f"[online_run] {c.name} exited unexpectedly ({rc}); restarting")
                elif now >= restart_at[c.name]:
                    del restart_at[c.name]
                    c.restarts += 1
                    c.start()
            if all(c.gave_up for c in children) or children[0].gave_up:
                status = "failed"
                break
            if now - t_hb >= float(sv["heartbeat_every_s"]):
                t_hb = now
                heartbeat(status)
            time.sleep(0.5)
    except KeyboardInterrupt:
        log("[online_run] interrupted; stopping children")
    # ---- stop
    if status == "running":
        status = "stopped"
    stop.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"), encoding="utf-8")
    heartbeat("stopping")
    deadline = time.monotonic() + float(sv["stop_grace_s"])
    while any(c.alive for c in children) and time.monotonic() < deadline:
        time.sleep(0.2)
    for c in children:
        if c.alive:
            log(f"[online_run] {c.name} did not stop in time; killing")
            c.proc.kill()
            c.proc.wait(10)
        c.last_exit = c.poll()
        c.close_log()
    heartbeat(status)
    log(f"[online_run] {status}: " + ", ".join(f"{c.name} starts={c.starts} exit={c.last_exit}" for c in children))
    return {"status": status, "children": {c.name: c.status() for c in children}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="online SAC supervisor (actor + learner)")
    ap.add_argument("--config", default=None, help="YAML on top of configs/online_sac.yaml")
    ap.add_argument("--run", default=None, help="run name (default: timestamp)")
    ap.add_argument("--runs-root", default=str(ROOT / "runs" / "online"))
    ap.add_argument("--run-dir", default=None, help="explicit run directory (overrides --runs-root/--run)")
    ap.add_argument("--hours", type=float, default=10.0)
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides, e.g. trust.hi_init=[500,600]")
    a = ap.parse_args(argv)
    overrides = parse_overrides(a.set)
    if a.host:
        overrides.setdefault("app", {})["host"] = a.host
    if a.port:
        overrides.setdefault("app", {})["port"] = int(a.port)
    cfg = load_config(a.config, overrides)
    run_dir = Path(a.run_dir) if a.run_dir else Path(a.runs_root) / (a.run or time.strftime("%Y%m%d_%H%M%S"))
    res = run_supervisor(run_dir, cfg, a.hours, a.host, a.port)
    return 0 if res["status"] == "stopped" else 1


if __name__ == "__main__":
    sys.exit(main())
