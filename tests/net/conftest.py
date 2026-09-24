from __future__ import annotations

import contextlib
import socket
import time

import pytest

from chase.sim.fake_twin import FakeTwin
from chase.sim.server import StubServerThread


@contextlib.contextmanager
def serve(twin: FakeTwin | None = None, **params):
    """Stub server with a FakeTwin on an ephemeral port, on a background asyncio thread."""
    twin = twin if twin is not None else FakeTwin()
    srv = StubServerThread(twin, "127.0.0.1", 0, **params)
    srv.start()
    try:
        yield srv
    finally:
        srv.stop()


@pytest.fixture
def stub():
    with serve() as srv:
        yield srv


def raw_client(port: int, timeout: float = 1.0) -> socket.socket:
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return s


def wait_until(pred, timeout: float = 1.0, step: float = 0.005) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if pred():
            return True
        time.sleep(step)
    return pred()
