"""Actor IO: a TcpBackend that returns EVERY frame (the per-step reward needs all packets) and an hourly-rotated
session logger whose parquet write runs off the real-time thread."""
from __future__ import annotations

import select
import threading
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from chase.envs.backends.tcp import TcpBackend, now_us
from chase.logging import COMMAND_SCHEMA, PACKET_SCHEMA, SessionLogger
from chase.protocol import Observation, ProtocolError

__all__ = ["ArraySessionLogger", "OnlineTcpBackend", "RotatingSessionLogger", "now_us"]


class OnlineTcpBackend(TcpBackend):
    def recv_all(self, timeout_s: float = 0.0) -> list[tuple[int, Observation]]:
        """Wait in select for up to timeout_s, drain the socket and return every complete frame as
        (t_arrival_us, Observation), oldest first. Socket errors / desync go through `_on_desync` (which raises
        ConnectionError when the backend was built with reconnect=False)."""
        sock = self._require()
        try:
            r, _, _ = select.select([sock], [], [], max(0.0, timeout_s))
        except (OSError, ValueError) as e:
            self._on_desync(e)
            return []
        if not r:
            return []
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
            return []
        if not frames:
            return []
        self.packets += len(frames)
        if self._last_t_arr is not None:
            self._inter.append(t_arr - self._last_t_arr)
        self._last_t_arr = t_arr
        self.last_obs = frames[-1]
        return [(t_arr, f) for f in frames]


_PK_DT = np.dtype([("t", np.int64), ("gx", np.int32), ("gy", np.int32), ("f8", np.int32), ("f9", np.int32),
                   ("ex", np.bool_), ("ey", np.bool_)])
_CMD_DT = np.dtype([("t", np.int64), ("kind", "U1"), ("a", np.float64), ("b", np.float64)])


class ArraySessionLogger(SessionLogger):
    """SessionLogger with the same files/schema (chase/logging.py), stored in numpy chunks so that a one-hour
    session is cheap to hold and fast to write."""

    CHUNK = 1 << 16

    def __init__(self, out_dir: str | Path, meta: dict | None = None) -> None:
        super().__init__(out_dir, meta)
        self._pk_chunks: list[np.ndarray] = []
        self._pk_cur = np.zeros(self.CHUNK, _PK_DT)
        self._pk_n = 0
        self._cmd_chunks: list[np.ndarray] = []
        self._cmd_cur = np.zeros(self.CHUNK, _CMD_DT)
        self._cmd_n = 0

    def log_packet(self, t_arrival_us: int, obs: Observation | tuple) -> None:
        if isinstance(obs, Observation):
            row = (int(t_arrival_us), obs.gx, obs.gy, obs.bx, obs.by, bool(obs.ex), bool(obs.ey))
        else:
            gx, gy, f8, f9, ex, ey = obs
            row = (int(t_arrival_us), int(gx), int(gy), int(f8), int(f9), bool(ex), bool(ey))
        self._pk_cur[self._pk_n] = row
        self._pk_n += 1
        if self._pk_n == self.CHUNK:
            self._pk_chunks.append(self._pk_cur)
            self._pk_cur = np.zeros(self.CHUNK, _PK_DT)
            self._pk_n = 0

    def log_command(self, t_send_us: int, kind: str, a: float, b: float) -> None:
        self._cmd_cur[self._cmd_n] = (int(t_send_us), str(kind), float(a), float(b))
        self._cmd_n += 1
        if self._cmd_n == self.CHUNK:
            self._cmd_chunks.append(self._cmd_cur)
            self._cmd_cur = np.zeros(self.CHUNK, _CMD_DT)
            self._cmd_n = 0

    @property
    def n_packets(self) -> int:
        return len(self._pk_chunks) * self.CHUNK + self._pk_n

    @property
    def n_commands(self) -> int:
        return len(self._cmd_chunks) * self.CHUNK + self._cmd_n

    def close(self) -> Path:
        if self.closed:
            return self.out_dir
        pk = np.concatenate([*self._pk_chunks, self._pk_cur[: self._pk_n]])
        cm = np.concatenate([*self._cmd_chunks, self._cmd_cur[: self._cmd_n]])
        pq.write_table(pa.table({"t_arrival_us": pk["t"], "gx": pk["gx"], "gy": pk["gy"], "f8": pk["f8"],
                                 "f9": pk["f9"], "ex": pk["ex"], "ey": pk["ey"]}, schema=PACKET_SCHEMA),
                       self.out_dir / "packets.parquet")
        pq.write_table(pa.table({"t_send_us": cm["t"], "kind": cm["kind"].astype(object), "a": cm["a"],
                                 "b": cm["b"]}, schema=COMMAND_SCHEMA), self.out_dir / "commands.parquet")
        n_pk, n_cmd = len(pk), len(cm)
        self._pk_chunks, self._cmd_chunks = [], []
        import json

        self.meta.update(n_packets=n_pk, n_commands=n_cmd)
        (self.out_dir / "meta.json").write_text(json.dumps(self.meta, indent=2, default=str), encoding="utf-8")
        self.closed = True
        return self.out_dir


class RotatingSessionLogger:
    """A new ArraySessionLogger directory every `rotate_s`; the old one is written by a background thread."""

    def __init__(self, root: str | Path, rotate_s: float = 3600.0, meta: dict | None = None,
                 enabled: bool = True) -> None:
        self.root = Path(root)
        self.rotate_s = float(rotate_s)
        self.meta = dict(meta or {})
        self.enabled = bool(enabled)
        self._threads: list[threading.Thread] = []
        self.cur: ArraySessionLogger | None = None
        self._t_open = 0.0
        if self.enabled:
            self._open()

    def _open(self) -> None:
        name = time.strftime("%Y%m%d_%H%M%S")
        d = self.root / name
        k = 1
        while d.exists():
            d = self.root / f"{name}_{k}"
            k += 1
        self.cur = ArraySessionLogger(d, {**self.meta, "backend": "tcp", "tool": "chase.online.actor"})
        self._t_open = time.monotonic()

    def log_packet(self, t_us: int, obs: Observation) -> None:
        if self.cur is not None:
            self.cur.log_packet(t_us, obs)

    def log_command(self, t_us: int, kind: str, a: float, b: float) -> None:
        if self.cur is not None:
            self.cur.log_command(t_us, kind, a, b)

    def maybe_rotate(self, meta: dict | None = None) -> bool:
        if self.cur is None or time.monotonic() - self._t_open < self.rotate_s:
            return False
        old = self.cur
        if meta:
            old.set_meta(**meta)
        self._open()
        th = threading.Thread(target=old.close, name="log-writer", daemon=False)
        th.start()
        self._threads = [t for t in self._threads if t.is_alive()] + [th]
        return True

    def close(self, meta: dict | None = None) -> None:
        if self.cur is not None:
            if meta:
                self.cur.set_meta(**meta)
            self.cur.close()
            self.cur = None
        for t in self._threads:
            t.join(60.0)
