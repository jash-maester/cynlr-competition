"""Event-driven live client: the skeleton the classical controllers plug into.

    uv run python scripts/run_live.py --backend stub --policy echo --lead 20 --seconds 10 --log runs/live/echo
    uv run python scripts/run_live.py --host 192.168.1.5 --port 6102 --policy random --seconds 60
    uv run python scripts/run_live.py --backend replay --replay runs/live/echo --policy hold

On every new packet (newest wins; older ones are drained and counted) the policy computes one command,
the backend sends it as a single 13-byte frame, and the logger records both. No sleeping loops: the
loop blocks in select() with a timeout. Stats (packet rate, inter-arrival p50/p95/max, obs_mode,
reconnects) are printed at the end.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chase.envs.backends.replay import ReplayBackend
from chase.envs.backends.tcp import TcpBackend
from chase.logging import SessionLogger
from chase.protocol import Observation


def _pane_defaults() -> tuple[int, int, int]:
    try:
        import yaml

        g = yaml.safe_load((ROOT / "configs" / "spec.yaml").read_text())["geometry"]
        return int(g["pane_w"]["value"]), int(g["pane_h"]["value"]), int(g["clamp_margin"]["value"])
    except Exception:  # noqa: BLE001
        return 1520, 1170, 28


class EchoPolicy:
    """Command the reported green (+ optional lead along its motion direction)."""

    def __init__(self, lead: float = 0.0) -> None:
        self.lead = lead
        self._prev: tuple[int, int] | None = None
        self._dir = (0.0, 0.0)

    def __call__(self, o: Observation) -> tuple[int, int]:
        g = (o.gx, o.gy)
        if self._prev is not None and g != self._prev:
            dx, dy = g[0] - self._prev[0], g[1] - self._prev[1]
            n = (dx * dx + dy * dy) ** 0.5
            self._dir = (dx / n, dy / n)
        self._prev = g
        return round(o.gx + self.lead * self._dir[0]), round(o.gy + self.lead * self._dir[1])


class HoldPolicy:
    def __init__(self, x: int, y: int) -> None:
        self.xy = (x, y)

    def __call__(self, o: Observation) -> tuple[int, int]:
        return self.xy


class RandomPolicy:
    def __init__(self, box: tuple[int, int, int, int], seed: int) -> None:
        self.box = box
        self.rng = random.Random(seed)

    def __call__(self, o: Observation) -> tuple[int, int]:
        L, T, R, B = self.box
        return self.rng.randrange(L, R), self.rng.randrange(T, B)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6102)
    ap.add_argument("--backend", choices=["tcp", "replay", "stub"], default="tcp",
                    help="stub = start an in-process stub server (FakeTwin / SingleTwin) and connect to it")
    ap.add_argument("--replay", default=None, help="log directory to replay (backend=replay)")
    ap.add_argument("--realtime", action="store_true", help="pace the replay on the wall clock")
    ap.add_argument("--policy", choices=["echo", "hold", "random"], default="echo")
    ap.add_argument("--lead", type=float, default=0.0, help="echo: px of lead along the green's motion")
    ap.add_argument("--hold", type=int, nargs=2, default=None, metavar=("X", "Y"))
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--log", default=None, help="output directory for packets/commands parquet + meta.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profile", default="nominal", help="stub: twin profile")
    ap.add_argument("--fake", action="store_true", help="stub: force FakeTwin instead of SingleTwin")
    ap.add_argument("--recv-timeout", type=float, default=0.05, help="s; select() timeout per loop")
    ap.add_argument("--speed", type=int, default=None, help="send a C frame with this speed at start")
    ap.add_argument("--size", type=float, default=None, help="send a C frame with this size at start")
    a = ap.parse_args(argv)

    W, H, M = _pane_defaults()
    if a.policy == "echo":
        policy = EchoPolicy(a.lead)
    elif a.policy == "hold":
        x, y = a.hold if a.hold else (W // 2, H // 2)
        policy = HoldPolicy(x, y)
    else:
        policy = RandomPolicy((M, M, W - M, H - M), a.seed)

    stub = None
    if a.backend == "stub":
        from chase.sim.server import StubServerThread, make_twin

        stub = StubServerThread(make_twin(a.profile, a.seed, prefer_real=not a.fake), "127.0.0.1", 0).start()
        a.host, a.port = stub.host, stub.port
        print(f"stub server on {a.host}:{a.port} ({type(stub.twin).__name__})")

    if a.backend == "replay":
        if not a.replay:
            ap.error("--replay DIR is required with --backend replay")
        backend = ReplayBackend(a.replay, realtime=a.realtime)
    else:
        backend = TcpBackend(a.host, a.port)
    backend.connect()

    logger = SessionLogger(a.log, meta={"host": a.host, "port": a.port, "backend": a.backend, "policy": a.policy,
                                         "lead": a.lead, "seed": a.seed, "argv": sys.argv[1:]}) if a.log else None
    if a.speed is not None or a.size is not None:
        speed = a.speed if a.speed is not None else 200
        size = a.size if a.size is not None else 50.2556
        backend.send_config(speed, size)
        if logger:
            logger.log_command(time.perf_counter_ns() // 1000, "C", speed, size)

    t0 = time.perf_counter()
    n = 0
    t_first = None
    try:
        while time.perf_counter() - t0 < a.seconds:
            if a.backend == "replay" and backend.exhausted:
                break
            r = backend.recv_latest(a.recv_timeout)
            if r is None:
                continue
            t_arr, obs = r
            t_first = t_first if t_first is not None else t_arr
            x, y = backend.send_position(*policy(obs))
            n += 1
            if logger:
                logger.log_packet(t_arr, obs)
                logger.log_command(time.perf_counter_ns() // 1000, "P", x, y)
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = time.perf_counter() - t0
        st = backend.stats()
        st["obs_mode"] = backend.obs_mode
        st["loop_iterations"] = n
        st["elapsed_s"] = round(elapsed, 3)
        st["packet_rate_hz"] = round(st["packets"] / elapsed, 1) if elapsed > 0 else None
        if logger:
            logger.set_meta(obs_mode=backend.obs_mode, stats=st)
            logger.close()
            print(f"log written to {logger.out_dir}")
        backend.close()
        if stub is not None:
            st["stub_server"] = stub.stats.as_dict()
            if hasattr(stub.twin, "error_pct"):
                st["stub_error_pct"] = round(stub.twin.error_pct(), 3)
            stub.stop()
        ia = st.get("inter_arrival_us") or {}
        print(f"packets {st['packets']} in {elapsed:.2f} s → {st['packet_rate_hz']} Hz; skipped {st['skipped']}; "
              f"commands {n}; obs_mode {st['obs_mode']}; reconnects {st['reconnects']}")
        if ia.get("p50") is not None:
            print(f"inter-arrival µs: p50 {ia['p50']:.0f}  p95 {ia['p95']:.0f}  p99 {ia['p99']:.0f}  max {ia['max']}")
        print(json.dumps(st, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
