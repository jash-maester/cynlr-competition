"""TcpBackend: the real-time client side of the wire (works against the app and the stub server).

Real-time hygiene (plans/KICKOFF.md §0): TCP_NODELAY, non-blocking socket, `select` with a timeout
(never a sleeping poll loop), drain everything available and act on the NEWEST frame, one `send()`
per 13-byte 'P' frame, coordinates whose big-endian payload contains 0D 0A are dithered by ±1 px
(the app's CRLF-mode read would end early), reconnect on desync (ProtocolError / peer close).

Bytes 8–15 of the observation are auto-detected: "abs_diff" (|gx − bx|, |gy − by|; SPEC §5) or
"blue_pos" (the manual's reading). Until enough evidence is in, `obs_mode == "unknown"`.
"""
from __future__ import annotations

import select
import socket
import struct
import time
from collections import deque

import numpy as np

from chase import protocol
from chase.platform_timing import enable_high_res_timer
from chase.protocol import CRLF, Observation, ObsFramer, ProtocolError

__all__ = ["TcpBackend", "dither_xy", "payload_has_crlf"]

_DITHER_STEPS = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (0, 2), (0, -2))


def payload_has_crlf(x: int, y: int, order: str = "big") -> bool:
    """True if the 8 payload bytes of a 'P' frame (x, y) contain a CRLF pair (inside x, inside y, or
    spanning the two)."""
    fmt = ">ii" if order == "big" else "<ii"
    return CRLF in struct.pack(fmt, int(x), int(y))


def dither_xy(x: int, y: int, order: str = "big") -> tuple[int, int]:
    """Return (x, y) or the nearest ±1/±2 px neighbour whose payload carries no CRLF pair."""
    x, y = int(x), int(y)
    if not payload_has_crlf(x, y, order):
        return x, y
    for dx, dy in _DITHER_STEPS:
        if not payload_has_crlf(x + dx, y + dy, order):
            return x + dx, y + dy
    return x, y  # unreachable in practice


def now_us() -> int:
    return time.perf_counter_ns() // 1000


class TcpBackend:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 6102,
        *,
        order: str = "big",
        connect_timeout_s: float = 2.0,
        reconnect: bool = True,
        reconnect_attempts: int = 20,
        reconnect_backoff_s: float = 0.05,
        history: int = 200_000,
        detect_votes: int = 4,
    ) -> None:
        self.host, self.port = host, port
        self.order = order
        self.connect_timeout_s = connect_timeout_s
        self.reconnect = reconnect
        self.reconnect_attempts = reconnect_attempts
        self.reconnect_backoff_s = reconnect_backoff_s
        self.detect_votes = detect_votes
        self._sock: socket.socket | None = None
        self._framer = ObsFramer(order)
        self._fmt = ">" if order == "big" else "<"
        # stats
        self.packets = 0
        self.skipped = 0
        self.reconnects = 0
        self.desyncs = 0
        self.partial_sends = 0
        self.dithered = 0
        self.commands_sent = 0
        self.configs_sent = 0
        self.dropped_commands = 0
        self._last_t_arr: int | None = None
        self._inter = deque(maxlen=history)  # µs between successive recv_latest() hits
        self._recent_cmds: deque[tuple[int, int, int]] = deque(maxlen=8)  # (t_send_us, x, y)
        self._votes = {"abs_diff": 0, "blue_pos": 0}
        self._obs_mode = "unknown"
        self.last_obs: Observation | None = None
        self.last_error: str | None = None

    # ---- connection ----------------------------------------------------------------------------
    @property
    def connected(self) -> bool:
        return self._sock is not None

    def connect(self, host: str | None = None, port: int | None = None) -> None:
        enable_high_res_timer()  # Windows: 1 ms waits instead of ~15.6 ms (chase/platform_timing.py)
        if host is not None:
            self.host = host
        if port is not None:
            self.port = port
        self.close()
        s = socket.create_connection((self.host, self.port), timeout=self.connect_timeout_s)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.setblocking(False)
        self._sock = s
        self._framer = ObsFramer(self.order)

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _on_desync(self, err: BaseException) -> None:
        self.desyncs += 1
        self.last_error = f"{type(err).__name__}: {err}"
        self.close()
        if not self.reconnect:
            raise ConnectionError(self.last_error) from err
        self._reconnect()

    def _reconnect(self) -> None:
        for attempt in range(self.reconnect_attempts):
            try:
                self.connect()
                self.reconnects += 1
                return
            except OSError:
                time.sleep(self.reconnect_backoff_s * (1 + attempt))
        raise ConnectionError(f"reconnect to {self.host}:{self.port} failed after {self.reconnect_attempts} tries")

    def _require(self) -> socket.socket:
        if self._sock is None:
            if not self.reconnect:
                raise ConnectionError("not connected")
            self._reconnect()
        assert self._sock is not None
        return self._sock

    # ---- receive -------------------------------------------------------------------------------
    def recv_latest(self, timeout_s: float = 0.0) -> tuple[int, Observation] | None:
        """Block in select for up to timeout_s, then drain the socket and return the newest frame as
        (t_arrival_us, Observation), or None. Frames older than the newest are counted in `skipped`."""
        sock = self._require()
        try:
            r, _, _ = select.select([sock], [], [], max(0.0, timeout_s))
        except (OSError, ValueError) as e:
            self._on_desync(e)
            return None
        if not r:
            return None
        t_arr = now_us()
        frames: list[Observation] = []
        try:
            while True:
                try:
                    data = sock.recv(65536)
                except BlockingIOError:
                    break
                if not data:
                    raise ConnectionError("peer closed the connection")
                frames.extend(self._framer.feed(data))
        except (ProtocolError, ConnectionError, OSError) as e:
            self._on_desync(e)
            return None
        if not frames:
            return None
        self.packets += len(frames)
        self.skipped += len(frames) - 1
        if self._last_t_arr is not None:
            self._inter.append(t_arr - self._last_t_arr)
        self._last_t_arr = t_arr
        obs = frames[-1]
        self.last_obs = obs
        self._classify(obs)
        return t_arr, obs

    def _classify(self, o: Observation) -> None:
        if not self._recent_cmds:
            return
        blue = any((o.bx, o.by) == (x, y) for _, x, y in self._recent_cmds)
        diff = any((o.bx, o.by) == (abs(o.gx - x), abs(o.gy - y)) for _, x, y in self._recent_cmds)
        if blue == diff:  # ambiguous or no match: no vote
            return
        self._votes["blue_pos" if blue else "abs_diff"] += 1
        a, b = self._votes["abs_diff"], self._votes["blue_pos"]
        if a >= self.detect_votes and a >= 3 * b:
            self._obs_mode = "abs_diff"
        elif b >= self.detect_votes and b >= 3 * a:
            self._obs_mode = "blue_pos"

    @property
    def obs_mode(self) -> str:
        return self._obs_mode

    # ---- send ----------------------------------------------------------------------------------
    def _send_frame(self, frame: bytes) -> bool:
        sock = self._require()
        try:
            n = sock.send(frame)
            if n < len(frame):  # rare (full send buffer); finish the frame rather than leave it partial
                self.partial_sends += 1
                sock.setblocking(True)
                try:
                    sock.sendall(frame[n:])
                finally:
                    sock.setblocking(False)
            return True
        except OSError as e:
            self.dropped_commands += 1
            self._on_desync(e)
            return False

    def send_position(self, x: int, y: int) -> tuple[int, int]:
        """One send() of the 13-byte 'P' frame. Returns the coordinates actually sent (after dither)."""
        xs, ys = dither_xy(x, y, self.order)
        if (xs, ys) != (int(x), int(y)):
            self.dithered += 1
        if self._send_frame(protocol.encode_position(xs, ys, self.order)):
            self.commands_sent += 1
            self._recent_cmds.append((now_us(), xs, ys))
        return xs, ys

    def send_config(self, speed: int, size: float) -> None:
        if self._send_frame(protocol.encode_config(int(speed), float(size), self.order)):
            self.configs_sent += 1

    # ---- stats ---------------------------------------------------------------------------------
    def inter_arrival_us(self) -> np.ndarray:
        return np.asarray(self._inter, dtype=np.int64)

    def stats(self) -> dict:
        ia = self.inter_arrival_us()
        pct = (
            {"p50": float(np.percentile(ia, 50)), "p95": float(np.percentile(ia, 95)),
             "p99": float(np.percentile(ia, 99)), "max": int(ia.max()), "mean": float(ia.mean())}
            if ia.size
            else {"p50": None, "p95": None, "p99": None, "max": None, "mean": None}
        )
        return {
            "packets": self.packets,
            "skipped": self.skipped,
            "reconnects": self.reconnects,
            "desyncs": self.desyncs,
            "commands_sent": self.commands_sent,
            "configs_sent": self.configs_sent,
            "dropped_commands": self.dropped_commands,
            "partial_sends": self.partial_sends,
            "dithered": self.dithered,
            "obs_mode": self._obs_mode,
            "votes": dict(self._votes),
            "inter_arrival_us": pct,
            "last_error": self.last_error,
        }
