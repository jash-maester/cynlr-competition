"""Live: echo + learned offset (chase/live/echo_learn.py) against the app, with the reach limiter.

    uv run python scripts/run_echo_learn.py --seconds 60 --size 50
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

from chase.envs.backends.tcp import TcpBackend
from chase.live.echo_learn import EchoLearn
from chase.live.reach import ReachLimiter
from chase.platform_timing import enable_high_res_timer, tune_process


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6102)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--size", type=float, default=50.0)
    ap.add_argument("--dt-ms", type=float, default=8.0)
    a = ap.parse_args()
    enable_high_res_timer()
    tune_process()
    ctl = EchoLearn(size_pct=a.size)
    ctl.reach = ReachLimiter()
    be = TcpBackend()
    be.connect(a.host, a.port)
    t0 = time.perf_counter()
    nxt = t0
    n_sent = 0
    while time.perf_counter() - t0 < a.seconds:
        r = be.recv_latest()
        if r:
            t_us, o = r
            ctl.observe(t_us / 1000.0, o.gx, o.gy, o.bx, o.by, bool(o.ex), bool(o.ey))
            ctl.reach.observe(t_us / 1000.0, o.gx, o.gy, o.bx, o.by)
        now = time.perf_counter()
        if now >= nxt:
            xy = ctl.command(now * 1000.0)
            if xy is not None:
                be.send_position(*xy)
                ctl.reach.record(now * 1000.0, *xy)
                n_sent += 1
            nxt += a.dt_ms / 1000.0
        time.sleep(0.0005)
    be.close()
    out = {**ctl.summary(), "sent": n_sent, **ctl.reach.diagnostics()}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
