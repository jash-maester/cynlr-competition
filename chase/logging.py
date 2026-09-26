"""Session logs: packets and commands → parquet (pyarrow) + meta.json.

Schema (chase/sim/INTERFACES.md):
    packets.parquet   t_arrival_us:int64, gx:int32, gy:int32, f8:int32, f9:int32, ex:bool, ey:bool
    commands.parquet  t_send_us:int64, kind:string ('P'|'C'), a:float64, b:float64   (P: x, y; C: speed, size)
    meta.json         free-form: host/port/backend/obs_mode/stats/counts + whatever the caller adds
Times are µs from time.perf_counter_ns() // 1000 (monotonic, same clock for both tables).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import pyarrow as pa
import pyarrow.parquet as pq

from chase.protocol import Observation

PACKET_SCHEMA = pa.schema(
    [("t_arrival_us", pa.int64()), ("gx", pa.int32()), ("gy", pa.int32()), ("f8", pa.int32()),
     ("f9", pa.int32()), ("ex", pa.bool_()), ("ey", pa.bool_())]
)
COMMAND_SCHEMA = pa.schema(
    [("t_send_us", pa.int64()), ("kind", pa.string()), ("a", pa.float64()), ("b", pa.float64())]
)


class SessionLogger:
    """Append packets/commands in memory; `close()` writes the three files. Usable as a context manager."""

    def __init__(self, out_dir: str | Path, meta: dict | None = None) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.meta: dict = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), **(meta or {})}
        self._pk: list[tuple] = []
        self._cmd: list[tuple] = []
        self.closed = False

    def log_packet(self, t_arrival_us: int, obs: Observation | tuple) -> None:
        if isinstance(obs, Observation):
            self._pk.append((int(t_arrival_us), obs.gx, obs.gy, obs.bx, obs.by, bool(obs.ex), bool(obs.ey)))
        else:
            gx, gy, f8, f9, ex, ey = obs
            self._pk.append((int(t_arrival_us), int(gx), int(gy), int(f8), int(f9), bool(ex), bool(ey)))

    def log_command(self, t_send_us: int, kind: str, a: float, b: float) -> None:
        self._cmd.append((int(t_send_us), str(kind), float(a), float(b)))

    def set_meta(self, **kw) -> None:
        self.meta.update(kw)

    @property
    def n_packets(self) -> int:
        return len(self._pk)

    @property
    def n_commands(self) -> int:
        return len(self._cmd)

    def close(self) -> Path:
        if self.closed:
            return self.out_dir
        cols = list(zip(*self._pk)) if self._pk else [[] for _ in PACKET_SCHEMA.names]
        pq.write_table(pa.table({n: list(c) for n, c in zip(PACKET_SCHEMA.names, cols)}, schema=PACKET_SCHEMA),
                       self.out_dir / "packets.parquet")
        cols = list(zip(*self._cmd)) if self._cmd else [[] for _ in COMMAND_SCHEMA.names]
        pq.write_table(pa.table({n: list(c) for n, c in zip(COMMAND_SCHEMA.names, cols)}, schema=COMMAND_SCHEMA),
                       self.out_dir / "commands.parquet")
        self.meta.update(n_packets=len(self._pk), n_commands=len(self._cmd))
        (self.out_dir / "meta.json").write_text(json.dumps(self.meta, indent=2, default=str), encoding="utf-8")
        self.closed = True
        return self.out_dir

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


@dataclass
class Session:
    packets: pa.Table
    commands: pa.Table
    meta: dict

    def packet_rows(self) -> list[tuple[int, Observation]]:
        p = self.packets
        cols = [p.column(n).to_pylist() for n in PACKET_SCHEMA.names]
        return [(t, Observation(gx, gy, f8, f9, ex, ey)) for t, gx, gy, f8, f9, ex, ey in zip(*cols)]

    def command_rows(self) -> list[tuple[int, str, float, float]]:
        c = self.commands
        return list(zip(*[c.column(n).to_pylist() for n in COMMAND_SCHEMA.names]))


def read_session(log_dir: str | Path) -> Session:
    d = Path(log_dir)
    meta_path = d / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return Session(
        packets=pq.read_table(d / "packets.parquet"),
        commands=pq.read_table(d / "commands.parquet"),
        meta=meta,
    )
