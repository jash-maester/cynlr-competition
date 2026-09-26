"""Stub of the application's TCP RX / TX loops (re/SPEC.md §4, §5) on the wire.

Driven by a TwinLike object and the wall clock (twin time = µs since the server started):

* one client at a time (the listener stays open; a second client is accepted by the kernel but waits
  until the first one disconnects, like the app whose accept lives in the TX loop);
* RX: `TCP Read(3, CRLF, 30 ms)` header → dispatch on byte 0 → `TCP Read(10 | 14, CRLF, 30 ms)` payload →
  apply → 5 ms exit-notifier poll (the ≈5 ms apply floor). Idle timeout (no header in 30 ms) →
  optional jump to (0,0). Bad header → `TCP Read(2000, Immediate, 30 ms)` flush + "bad command" log.
  CRLF-mode quirk: a 0D 0A pair *inside* a payload ends the read early → the short payload is
  Type-Cast as-is (zero-padded) → misparse, and the leftover bytes become the next header;
* TX: one 20-byte `encode_observation(twin.packet_fields())` per TX period (twin-driven schedule when
  `tx_period_ms=None`), TCP_NODELAY on.

`run_stub_server()` blocks; `StubServerThread` runs the same server on a background thread (tests,
`scripts/run_live.py --backend stub`).  CLI: `uv run python -m chase.sim.server --profile nominal`.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import random
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

from chase import protocol
from chase.platform_timing import enable_high_res_timer
from chase.protocol import CRLF, Observation
from chase.sim.fake_twin import FakeTwin, TwinLike

log = logging.getLogger("chase.sim.server")

__all__ = ["ServerParams", "StubServer", "StubServerThread", "TwinLike", "make_twin", "run_stub_server"]


@dataclass
class ServerParams:
    tx_period_ms: float | None = 6.5  # None → follow twin.next_tx_time_us
    tx_jitter_ms: float = 0.0  # Gaussian σ added to every TX period (wall-clock schedule only)
    rx_apply_floor_ms: float = 5.0  # exit-notifier poll after every RX iteration
    rx_idle_timeout_ms: float = 30.0  # TCP Read timeout (header and payload)
    idle_jump: bool = True  # idle timeout → twin.apply_command(0, 0)
    flush_bytes: int = 2000  # bad header → immediate-mode read of up to this many bytes
    order: str = "big"
    seed: int = 0
    oob_penalty_ms: float = 0.0  # extra RX-loop time per out-of-box 'P' command (the app logs each one); 0 = off


@dataclass
class ServerStats:
    clients: int = 0
    packets_sent: int = 0
    commands: int = 0
    configs: int = 0
    idle_events: int = 0
    partial_headers: int = 0
    short_payloads: int = 0
    bad_headers: int = 0
    flushed_bytes: int = 0
    tx_late_us_max: int = 0
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d.pop("extra")
        d.update(self.extra)
        return d


class _CrlfReader:
    """LabVIEW `TCP Read` emulation (CRLF and Immediate modes) on top of an asyncio StreamReader.

    CRLF mode returns as soon as a CRLF pair is seen (bytes after it are pushed back) or when `n` bytes
    have been read; on timeout it returns the partial data (LabVIEW error 56 with data-out = partial).
    """

    def __init__(self, reader: asyncio.StreamReader) -> None:
        self._r = reader
        self._pending = bytearray()

    async def _chunk(self, n: int, deadline: float) -> bytes | None:
        """Up to n bytes; b'' on EOF; None on timeout."""
        if self._pending:
            chunk = bytes(self._pending[:n])
            del self._pending[:n]
            return chunk
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            return None
        try:
            return await asyncio.wait_for(self._r.read(n), remaining)
        except TimeoutError:
            return None

    async def read_crlf(self, n: int, timeout_s: float) -> tuple[bytes, str]:
        """Returns (data, status) with status in {"ok", "timeout", "eof"}."""
        deadline = asyncio.get_running_loop().time() + timeout_s
        buf = bytearray()
        while True:
            chunk = await self._chunk(n - len(buf), deadline)
            if chunk is None:
                return bytes(buf), "timeout"
            if not chunk:
                return bytes(buf), "eof"
            buf += chunk
            i = buf.find(CRLF)
            if i >= 0:
                end = i + 2
                if end < len(buf):
                    self._pending[:0] = buf[end:]
                    del buf[end:]
                return bytes(buf), "ok"
            if len(buf) >= n:
                return bytes(buf), "ok"

    async def read_immediate(self, n: int, timeout_s: float) -> bytes:
        """Immediate mode: whatever is available (≤ n), waiting up to timeout_s for the first byte."""
        deadline = asyncio.get_running_loop().time() + timeout_s
        chunk = await self._chunk(n, deadline)
        return chunk or b""


class StubServer:
    def __init__(
        self,
        twin: TwinLike,
        host: str = "127.0.0.1",
        port: int = 6102,
        params: ServerParams | None = None,
    ) -> None:
        self.twin = twin
        self.host = host
        self.port = port
        self.p = params or ServerParams()
        self.stats = ServerStats()
        self._server: asyncio.AbstractServer | None = None
        self._lock = asyncio.Lock()
        self._handlers: set[asyncio.Task] = set()
        self._t0_ns = time.perf_counter_ns()
        self._rng = random.Random(self.p.seed)
        self._fmt = ">" if self.p.order == "big" else "<"

    # ---- clock ---------------------------------------------------------------------------------
    def now_us(self) -> int:
        return (time.perf_counter_ns() - self._t0_ns) // 1000

    def _advance(self) -> int:
        t = self.now_us()
        self.twin.advance_to(t)
        return t

    # ---- lifecycle -----------------------------------------------------------------------------
    async def start(self) -> int:
        self._t0_ns = time.perf_counter_ns()
        self._server = await asyncio.start_server(self._handle, self.host, self.port)
        self.port = self._server.sockets[0].getsockname()[1]
        log.info("stub server listening on %s:%d", self.host, self.port)
        return self.port

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            for t in list(self._handlers):
                t.cancel()
            await asyncio.gather(*self._handlers, return_exceptions=True)
            await self._server.wait_closed()
            self._server = None

    # ---- connection ----------------------------------------------------------------------------
    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._handlers.add(task)
        peer = writer.get_extra_info("peername")
        if self._lock.locked():
            log.info("client %s queued (one client at a time)", peer)
        tasks: set[asyncio.Task] = set()
        try:
            async with self._lock:
                sock = writer.get_extra_info("socket")
                if sock is not None:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.stats.clients += 1
                log.info("client %s connected", peer)
                tasks = {
                    asyncio.create_task(self._rx_loop(reader), name="stub-rx"),
                    asyncio.create_task(self._tx_loop(writer), name="stub-tx"),
                }
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    if (exc := t.exception()) is not None:
                        log.exception("stub task %s failed", t.get_name(), exc_info=exc)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass
            self._handlers.discard(task)
            log.info("client %s disconnected", peer)

    def _typecast(self, payload: bytes, fmt: str) -> tuple:
        """LabVIEW Type Cast of the raw read result: first `size` bytes, zero-padded if short (🟡)."""
        size = struct.calcsize(fmt)
        if len(payload) < size:
            self.stats.short_payloads += 1
            payload = payload + b"\0" * (size - len(payload))
        return struct.unpack(fmt, payload[:size])

    async def _rx_loop(self, reader: asyncio.StreamReader) -> None:
        try:
            await self._rx_iterations(reader)
        except (ConnectionError, OSError) as e:
            log.debug("rx loop ended: %s", e)

    async def _tx_loop(self, writer: asyncio.StreamWriter) -> None:
        try:
            await self._tx_iterations(writer)
        except (ConnectionError, OSError) as e:
            log.debug("tx loop ended: %s", e)

    async def _rx_iterations(self, reader: asyncio.StreamReader) -> None:
        p = self.p
        cr = _CrlfReader(reader)
        idle_s = p.rx_idle_timeout_ms / 1000.0
        while True:
            hdr, st = await cr.read_crlf(3, idle_s)
            if st == "eof":
                return
            if st == "timeout":
                # error 56: Boolean 2.Left/Top ← TypeCast(partial header) — (0,0) assumed for an empty string ❓
                self.stats.idle_events += 1
                if hdr:
                    self.stats.partial_headers += 1
                if p.idle_jump:
                    self._advance()
                    self.twin.apply_command(0, 0)
            else:
                mode = hdr[:1]
                if mode == b"P":
                    payload, st2 = await cr.read_crlf(10, idle_s)
                    if st2 == "eof":
                        return
                    x, y = self._typecast(payload, self._fmt + "ii")
                    self._advance()
                    self.twin.apply_command(int(x), int(y))
                    self.stats.commands += 1
                    if hasattr(self.twin, "in_box") and not self.twin.in_box(int(x), int(y)):
                        self.stats.extra["oob_commands"] = self.stats.extra.get("oob_commands", 0) + 1
                        if p.oob_penalty_ms > 0:
                            await asyncio.sleep(p.oob_penalty_ms / 1000.0)
                elif mode == b"C":
                    payload, st2 = await cr.read_crlf(14, idle_s)
                    if st2 == "eof":
                        return
                    speed, size = self._typecast(payload, self._fmt + "id")  # speed is i32 (SPEC §4)
                    self._advance()
                    self.twin.apply_config(int(speed), float(size))
                    self.stats.configs += 1
                else:
                    self.stats.bad_headers += 1
                    junk = await cr.read_immediate(p.flush_bytes, idle_s)
                    self.stats.flushed_bytes += len(junk)
                    log.warning("bad command header %r; flushed %d bytes", hdr, len(junk))
            await asyncio.sleep(p.rx_apply_floor_ms / 1000.0)

    async def _tx_iterations(self, writer: asyncio.StreamWriter) -> None:
        p = self.p
        t_next = self.now_us()
        while True:
            while (dt := t_next - self.now_us()) > 0:
                await asyncio.sleep(dt / 1e6)
            t = self._advance()
            self.stats.tx_late_us_max = max(self.stats.tx_late_us_max, t - t_next)
            gx, gy, f8, f9, ex, ey = self.twin.packet_fields()
            writer.write(protocol.encode_observation(Observation(gx, gy, f8, f9, ex, ey), p.order))
            await writer.drain()
            self.stats.packets_sent += 1
            if p.tx_period_ms is None:
                t_next = max(int(self.twin.next_tx_time_us), t)
            else:
                period = p.tx_period_ms
                if p.tx_jitter_ms > 0:
                    period = max(0.5, self._rng.gauss(period, p.tx_jitter_ms))
                t_next = max(t_next + int(period * 1000), t)


# ---- entry points -------------------------------------------------------------------------------


async def serve(twin: TwinLike, host: str = "127.0.0.1", port: int = 6102, **params) -> None:
    server = StubServer(twin, host, port, ServerParams(**params))
    await server.serve_forever()


def run_stub_server(twin: TwinLike, host: str = "127.0.0.1", port: int = 6102, tx_period_ms: float | None = 6.5,
                    **params) -> None:
    """Blocking: serve until interrupted."""
    enable_high_res_timer()  # Windows: 1 ms waits instead of ~15.6 ms
    try:
        asyncio.run(serve(twin, host, port, tx_period_ms=tx_period_ms, **params))
    except KeyboardInterrupt:
        pass


class StubServerThread:
    """Runs a StubServer on a background asyncio thread. `port=0` picks an ephemeral port."""

    def __init__(self, twin: TwinLike, host: str = "127.0.0.1", port: int = 0, **params) -> None:
        self.twin = twin
        self.server = StubServer(twin, host, port, ServerParams(**params))
        self._ready = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._thread = threading.Thread(target=self._run, name="stub-server", daemon=True)
        self._error: BaseException | None = None

    @property
    def host(self) -> str:
        return self.server.host

    @property
    def port(self) -> int:
        return self.server.port

    @property
    def stats(self) -> ServerStats:
        return self.server.stats

    def _run(self) -> None:
        async def main() -> None:
            self._loop = asyncio.get_running_loop()
            self._stop = asyncio.Event()
            try:
                await self.server.start()
            except BaseException as e:  # noqa: BLE001
                self._error = e
                self._ready.set()
                return
            self._ready.set()
            await self._stop.wait()
            await self.server.stop()

        asyncio.run(main())

    def start(self) -> Self:
        enable_high_res_timer()  # Windows: 1 ms waits instead of ~15.6 ms
        self._thread.start()
        self._ready.wait(5.0)
        if self._error is not None:
            raise self._error
        return self

    def stop(self) -> None:
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(5.0)

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


def make_twin(profile: str = "nominal", seed: int = 0, speed: int | None = None, size: float | None = None,
              motion: str = "line", prefer_real: bool = True, clamp_hi=None) -> TwinLike:
    """SingleTwin(chase.sim.core) on the requested profile when importable, else FakeTwin."""
    if prefer_real:
        try:
            import yaml

            from chase.sim.core import SingleTwin  # type: ignore[attr-defined]
            from chase.sim.timing import load_profiles  # type: ignore[attr-defined]

            root = Path(__file__).resolve().parents[2]
            spec = yaml.safe_load((root / "configs" / "spec.yaml").read_text())
            profiles = load_profiles(str(root / "configs" / "sim_profiles.yaml"))
            twin = SingleTwin(spec, profiles[profile], seed=seed, speed=speed, size=size, clamp_hi=clamp_hi)
            log.info("using SingleTwin(profile=%s, seed=%d)", profile, seed)
            return twin
        except Exception as e:  # noqa: BLE001
            log.warning("SingleTwin unavailable (%s: %s); falling back to FakeTwin", type(e).__name__, e)
    return FakeTwin(motion=motion, speed=speed, size=size)


def _cli(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Chase-the-Dot stub TCP server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6102)
    ap.add_argument("--profile", default="nominal")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=int, default=None)
    ap.add_argument("--size", type=float, default=None)
    ap.add_argument("--motion", choices=["line", "circle"], default="line", help="FakeTwin motion")
    ap.add_argument("--fake", action="store_true", help="force FakeTwin even if SingleTwin is importable")
    ap.add_argument("--tx-period", type=float, default=6.5, help="ms; 0 → follow the twin's TX schedule")
    ap.add_argument("--tx-jitter", type=float, default=0.0, help="ms σ")
    ap.add_argument("--rx-floor", type=float, default=5.0, help="ms apply floor")
    ap.add_argument("--no-idle-jump", action="store_true")
    ap.add_argument("--clamp-hi", type=int, nargs=2, default=None, metavar=("X", "Y"),
                    help="tighter command clamp (like the real app's per-launch box); default: pane - 28")
    ap.add_argument("--oob-penalty", type=float, default=0.0, help="ms of RX-loop delay per out-of-box command")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(asctime)s %(message)s")
    twin = make_twin(a.profile, a.seed, a.speed, a.size, a.motion, prefer_real=not a.fake, clamp_hi=a.clamp_hi)
    run_stub_server(
        twin, a.host, a.port, tx_period_ms=(None if a.tx_period <= 0 else a.tx_period),
        tx_jitter_ms=a.tx_jitter, rx_apply_floor_ms=a.rx_floor, idle_jump=not a.no_idle_jump, seed=a.seed,
        oob_penalty_ms=a.oob_penalty,
    )


if __name__ == "__main__":
    _cli()
