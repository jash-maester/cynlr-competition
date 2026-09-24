"""ReplayBackend: re-feeds a logged session through the TcpBackend interface.

* `recv_latest()` returns the logged packets in order with their logged `t_arrival_us`. In the default
  (deterministic) mode every call yields exactly one packet, regardless of `timeout_s` and wall time,
  so a policy sees the identical observation sequence on every run. With `realtime=True` packets are
  paced on the wall clock (drain-to-latest applies, `skipped` counts what the caller was too slow for).
* `send_position()` / `send_config()` record instead of sending (same dither as the live client so the
  recorded coordinates match what would have gone on the wire). The virtual send time is the arrival
  time of the last delivered packet (deterministic).
"""
from __future__ import annotations

import time
from pathlib import Path

from chase.envs.backends.tcp import dither_xy
from chase.logging import Session, read_session
from chase.protocol import Observation

__all__ = ["ReplayBackend"]


class ReplayBackend:
    def __init__(self, log_dir: str | Path, *, realtime: bool = False, speed: float = 1.0,
                 order: str = "big") -> None:
        self.log_dir = Path(log_dir)
        self.session: Session = read_session(self.log_dir)
        self._rows = self.session.packet_rows()
        self.realtime = realtime
        self.speed = speed
        self.order = order
        self.host, self.port = "replay", 0
        self.sent: list[tuple[int, str, float, float]] = []
        self.packets = 0
        self.skipped = 0
        self.reconnects = 0
        self.dithered = 0
        self._i = 0
        self._t_wall0: int | None = None
        self._t_log0: int | None = None
        self._t_virtual = self._rows[0][0] if self._rows else 0
        self.last_obs: Observation | None = None

    # ---- TcpBackend interface ------------------------------------------------------------------
    @property
    def connected(self) -> bool:
        return True

    def connect(self, host: str | None = None, port: int | None = None) -> None:
        self._i = 0
        self._t_wall0 = None
        self.packets = self.skipped = 0
        self.sent.clear()

    def close(self) -> None:
        pass

    @property
    def exhausted(self) -> bool:
        return self._i >= len(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def _deliver(self, i: int) -> tuple[int, Observation]:
        t, obs = self._rows[i]
        self._t_virtual = t
        self.last_obs = obs
        return t, obs

    def recv_latest(self, timeout_s: float = 0.0) -> tuple[int, Observation] | None:
        if self.exhausted:
            if self.realtime and timeout_s > 0:
                time.sleep(min(timeout_s, 0.01))
            return None
        if not self.realtime:
            self.packets += 1
            r = self._deliver(self._i)
            self._i += 1
            return r
        now = time.perf_counter_ns() // 1000
        if self._t_wall0 is None:
            self._t_wall0, self._t_log0 = now, self._rows[self._i][0]
        assert self._t_log0 is not None

        def due(i: int) -> int:  # wall time at which packet i "arrives"
            return self._t_wall0 + int((self._rows[i][0] - self._t_log0) / self.speed)

        wait = due(self._i) - now
        if wait > 0:
            if wait > timeout_s * 1e6:
                time.sleep(max(0.0, timeout_s))
                return None
            time.sleep(wait / 1e6)
            now = time.perf_counter_ns() // 1000
        j = self._i
        while j + 1 < len(self._rows) and due(j + 1) <= now:
            j += 1
        n = j - self._i + 1
        self.packets += n
        self.skipped += n - 1
        r = self._deliver(j)
        self._i = j + 1
        return r

    def send_position(self, x: int, y: int) -> tuple[int, int]:
        xs, ys = dither_xy(x, y, self.order)
        if (xs, ys) != (int(x), int(y)):
            self.dithered += 1
        self.sent.append((self._t_virtual, "P", float(xs), float(ys)))
        return xs, ys

    def send_config(self, speed: int, size: float) -> None:
        self.sent.append((self._t_virtual, "C", float(speed), float(size)))

    @property
    def obs_mode(self) -> str:
        return str(self.session.meta.get("obs_mode", "unknown"))

    def stats(self) -> dict:
        return {
            "packets": self.packets,
            "skipped": self.skipped,
            "reconnects": 0,
            "commands_sent": sum(1 for s in self.sent if s[1] == "P"),
            "configs_sent": sum(1 for s in self.sent if s[1] == "C"),
            "dithered": self.dithered,
            "obs_mode": self.obs_mode,
            "log_dir": str(self.log_dir),
            "total_logged": len(self._rows),
            "logged_commands": self.session.commands.num_rows,
        }
