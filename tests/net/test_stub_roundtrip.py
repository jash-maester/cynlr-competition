"""Stub server ↔ TcpBackend on localhost: rate, commands, RX quirks (partial, bad header, idle), dither."""
from __future__ import annotations

import socket
import struct
import time

import pytest

from chase import protocol
from chase.envs.backends.tcp import TcpBackend, dither_xy, payload_has_crlf
from chase.protocol import ProtocolError
from chase.sim.fake_twin import FakeTwin

from .conftest import raw_client, serve, wait_until


def _echo_session(port: int, seconds: float, lead: int = 30) -> tuple[TcpBackend, float, int]:
    b = TcpBackend("127.0.0.1", port)
    b.connect()
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < seconds:
        r = b.recv_latest(0.05)
        if r is None:
            continue
        _, o = r
        n += 1
        b.send_position(o.gx + lead, o.gy + lead)
    return b, time.perf_counter() - t0, n


def test_roundtrip_rate_and_commands(stub):
    twin = stub.twin
    b, elapsed, n = _echo_session(stub.port, 0.6)
    st = b.stats()
    rate = st["packets"] / elapsed
    assert 100 < rate < 220, st  # TX period 6.5 ms → ≈154 Hz
    assert st["skipped"] == 0 and st["reconnects"] == 0
    assert st["inter_arrival_us"]["p95"] < 12_000
    # FakeTwin received our P commands (≈ one per packet, ≥ 5 ms apart)
    assert wait_until(lambda: len(twin.commands) >= n - 2, 0.3)
    _, x, y = twin.commands[-1]
    lx, ly = b._recent_cmds[-1][1:]
    assert (x, y) == twin.clamp(lx, ly)
    assert stub.stats.bad_headers == 0 and stub.stats.short_payloads == 0
    b.close()


@pytest.mark.parametrize("abs_diff", [True, False])
def test_obs_mode_autodetect(abs_diff):
    with serve(FakeTwin(obs_abs_diff=abs_diff)) as srv:
        b, _, _ = _echo_session(srv.port, 0.4)
        assert b.obs_mode == ("abs_diff" if abs_diff else "blue_pos"), b.stats()["votes"]
        b.close()


def test_partial_frame_then_reconnect(stub):
    twin = stub.twin
    s = raw_client(stub.port)
    assert s.recv(20)  # served
    s.sendall(b"P\r\n" + struct.pack(">i", 256))  # header + half a payload, then silence
    time.sleep(0.1)
    # the app Type-Casts the partial payload as-is (zero-padded) and keeps going
    assert stub.stats.short_payloads == 1
    assert (256, 0) in [(x, y) for _, x, y in twin.raw_commands]
    s.sendall(protocol.encode_position(100, 100))
    assert wait_until(lambda: twin.raw_commands and twin.raw_commands[-1][1:] == (100, 100), 0.3)
    s.close()
    # a new client is served after the first one leaves
    b = TcpBackend("127.0.0.1", stub.port)
    b.connect()
    got = None
    for _ in range(20):
        got = b.recv_latest(0.05)
        if got:
            break
    assert got is not None
    b.close()


def test_bad_header_flush(stub):
    twin = stub.twin
    s = raw_client(stub.port)
    junk = bytes(range(1, 41))  # no CRLF inside
    s.sendall(b"XYZ" + junk)
    assert wait_until(lambda: stub.stats.bad_headers == 1, 0.3)
    time.sleep(0.05)
    assert stub.stats.flushed_bytes == len(junk)
    s.sendall(protocol.encode_position(200, 300))
    assert wait_until(lambda: twin.raw_commands and twin.raw_commands[-1][1:] == (200, 300), 0.3)
    s.close()


@pytest.mark.parametrize("idle_jump", [True, False])
def test_idle_timeout(idle_jump):
    twin = FakeTwin()
    with serve(twin, idle_jump=idle_jump) as srv:
        s = raw_client(srv.port)
        assert s.recv(20)
        time.sleep(0.12)  # > 3 × 30 ms idle timeout
        assert srv.stats.idle_events >= 2
        jumps = [(x, y) for _, x, y in twin.raw_commands]
        if idle_jump:
            assert jumps and all(j == (0, 0) for j in jumps)
        else:
            assert jumps == []
        s.close()


def test_drain_to_latest(stub):
    b = TcpBackend("127.0.0.1", stub.port)
    b.connect()
    time.sleep(0.1)  # ≈15 packets pile up
    r = b.recv_latest(0.05)
    assert r is not None
    assert b.skipped >= 8 and b.packets == b.skipped + 1
    before = b.skipped
    r2 = b.recv_latest(0.05)  # next call gets the next packet(s) only
    assert r2 is not None and r2[0] > r[0]
    assert b.skipped - before <= 1
    b.close()


def test_single_client_at_a_time(stub):
    a = raw_client(stub.port)
    assert a.recv(20)
    b = raw_client(stub.port, timeout=0.1)
    with pytest.raises(socket.timeout):
        b.recv(20)  # queued behind a
    a.close()
    b.settimeout(1.0)
    assert len(b.recv(20)) > 0
    b.close()


def test_dither_unit():
    assert payload_has_crlf(3338, 5) and payload_has_crlf(5, 3338)
    assert payload_has_crlf(13, 0x0A000000)  # 0D at the end of x, 0A at the start of y
    assert not payload_has_crlf(100, 200)
    for x, y in [(3338, 5), (5, 3338), (13, 0x0A000000), (3338, 3338)]:
        xs, ys = dither_xy(x, y)
        assert abs(xs - x) <= 2 and abs(ys - y) <= 2 and not payload_has_crlf(xs, ys)
    assert dither_xy(100, 200) == (100, 200)


def test_dither_on_the_wire():
    twin = FakeTwin(pane_w=5000, pane_h=5000)
    with serve(twin) as srv:
        b = TcpBackend("127.0.0.1", srv.port)
        b.connect()
        sent = b.send_position(3338, 100)
        assert sent != (3338, 100) and b.dithered == 1
        assert wait_until(lambda: twin.raw_commands and twin.raw_commands[-1][1:] == sent, 0.3)
        # the undithered frame really does desync the app's CRLF-mode reads
        b._send_frame(protocol.encode_position(3338, 100))
        assert wait_until(lambda: srv.stats.bad_headers >= 1, 0.3)
        assert srv.stats.short_payloads >= 1
        b.send_position(50, 60)
        assert wait_until(lambda: twin.raw_commands[-1][1:] == (50, 60), 0.3)
        b.close()


def test_reconnect_on_protocol_error(stub):
    b = TcpBackend("127.0.0.1", stub.port)
    b.connect()
    assert b.recv_latest(0.1) is not None

    class BadFramer:
        pending = 0

        def feed(self, data):
            raise ProtocolError("desync")

    b._framer = BadFramer()
    assert b.recv_latest(0.1) is None
    assert b.reconnects == 1 and b.desyncs == 1 and b.connected
    assert b.recv_latest(0.2) is not None  # served again on the fresh connection
    b.close()


def test_config_frame(stub):
    twin = stub.twin
    b = TcpBackend("127.0.0.1", stub.port)
    b.connect()
    b.send_config(300, 25.0)
    assert wait_until(lambda: twin.configs and twin.configs[-1][1:] == (300, 25.0), 0.3)
    b.close()
