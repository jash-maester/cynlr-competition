"""Wire protocol of the Chase-the-Dot application.

Frames (from the application manual; byte order 🟡 assumed big-endian — LabVIEW's default and the
order used by the app's saved-path files — until confirmed on the real app; see re/SPEC.md):

    app → client  (20 B):  i32 gx | i32 gy | i32 bx | i32 by | u8 ex | u8 ey | '\\r' | '\\n'
    client → app  'P' (13 B): 'P' '\\r' '\\n' | i32 x | i32 y | '\\r' '\\n'
    client → app  'C' (17 B): 'C' '\\r' '\\n' | u32 speed(100..500) | f64 size(10..100) | '\\r' '\\n'

The framer never splits on CRLF (those bytes can occur inside integer fields); it slices fixed-length
frames and validates the trailing CRLF.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

CRLF = b"\r\n"
OBS_LEN = 20
POS_LEN = 13
CFG_LEN = 17

SPEED_MIN, SPEED_MAX = 100, 500
SIZE_MIN, SIZE_MAX = 10.0, 100.0


class ProtocolError(ValueError):
    """Malformed frame."""


@dataclass(frozen=True, slots=True)
class Observation:
    gx: int
    gy: int
    bx: int
    by: int
    ex: bool
    ey: bool


def _fmt(order: str) -> str:
    if order not in ("big", "little"):
        raise ValueError("byte order must be 'big' or 'little'")
    return ">" if order == "big" else "<"


def encode_position(x: int, y: int, order: str = "big") -> bytes:
    """'P' frame (13 bytes)."""
    return b"P" + CRLF + struct.pack(_fmt(order) + "ii", int(x), int(y)) + CRLF


def encode_config(speed: int, size: float, order: str = "big") -> bytes:
    """'C' frame (17 bytes). Raises ValueError if out of the documented range."""
    if not (SPEED_MIN <= speed <= SPEED_MAX):
        raise ValueError(f"speed {speed} outside [{SPEED_MIN}, {SPEED_MAX}]")
    if not (SIZE_MIN <= size <= SIZE_MAX):
        raise ValueError(f"size {size} outside [{SIZE_MIN}, {SIZE_MAX}]")
    return b"C" + CRLF + struct.pack(_fmt(order) + "Id", int(speed), float(size)) + CRLF


def decode_observation(frame: bytes, order: str = "big") -> Observation:
    """Decode one 20-byte app → client frame. Raises ProtocolError on bad length/terminator."""
    if len(frame) != OBS_LEN:
        raise ProtocolError(f"expected {OBS_LEN} bytes, got {len(frame)}")
    if frame[-2:] != CRLF:
        raise ProtocolError("missing CRLF terminator")
    gx, gy, bx, by, ex, ey = struct.unpack(_fmt(order) + "iiiiBB", frame[:-2])
    return Observation(gx, gy, bx, by, bool(ex), bool(ey))


def encode_observation(o: Observation, order: str = "big") -> bytes:
    """Inverse of decode_observation (used by the stub server)."""
    return struct.pack(_fmt(order) + "iiiiBB", o.gx, o.gy, o.bx, o.by, int(o.ex), int(o.ey)) + CRLF


def decode_command(frame: bytes, order: str = "big") -> tuple[str, tuple]:
    """Decode a client → app frame (stub server side). Returns ('P', (x, y)) or ('C', (speed, size))."""
    if len(frame) < 3 or frame[1:3] != CRLF:
        raise ProtocolError("bad mode header")
    mode = frame[:1]
    if mode == b"P":
        if len(frame) != POS_LEN or frame[-2:] != CRLF:
            raise ProtocolError("bad P frame")
        return "P", struct.unpack(_fmt(order) + "ii", frame[3:11])
    if mode == b"C":
        if len(frame) != CFG_LEN or frame[-2:] != CRLF:
            raise ProtocolError("bad C frame")
        return "C", struct.unpack(_fmt(order) + "Id", frame[3:15])
    raise ProtocolError(f"unknown mode byte {mode!r}")


class ObsFramer:
    """Accumulates bytes from a socket and yields complete 20-byte observation frames.

    On a bad terminator it raises ProtocolError; the caller should reconnect (a desynced stream
    cannot be trusted because CRLF may legitimately appear inside integer fields).
    """

    __slots__ = ("_buf", "order")

    def __init__(self, order: str = "big") -> None:
        self._buf = bytearray()
        self.order = order

    def feed(self, data: bytes) -> list[Observation]:
        self._buf += data
        out: list[Observation] = []
        while len(self._buf) >= OBS_LEN:
            frame = bytes(self._buf[:OBS_LEN])
            del self._buf[:OBS_LEN]
            out.append(decode_observation(frame, self.order))
        return out

    def latest(self, data: bytes) -> Observation | None:
        """Feed and return only the newest complete frame (drain-to-latest)."""
        frames = self.feed(data)
        return frames[-1] if frames else None

    @property
    def pending(self) -> int:
        return len(self._buf)


class CmdFramer:
    """Stub-server side: accumulates client bytes and yields complete 'P'/'C' commands."""

    __slots__ = ("_buf", "order")

    def __init__(self, order: str = "big") -> None:
        self._buf = bytearray()
        self.order = order

    def feed(self, data: bytes) -> list[tuple[str, tuple]]:
        self._buf += data
        out: list[tuple[str, tuple]] = []
        while self._buf:
            mode = self._buf[:1]
            need = POS_LEN if mode == b"P" else CFG_LEN if mode == b"C" else None
            if need is None:
                raise ProtocolError(f"unknown mode byte {bytes(mode)!r}")
            if len(self._buf) < need:
                break
            frame = bytes(self._buf[:need])
            del self._buf[:need]
            out.append(decode_command(frame, self.order))
        return out
