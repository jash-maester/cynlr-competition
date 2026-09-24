"""SessionLogger → parquet → ReplayBackend determinism."""
from __future__ import annotations

import time

from chase.envs.backends.replay import ReplayBackend
from chase.envs.backends.tcp import TcpBackend
from chase.logging import SessionLogger, read_session
from chase.protocol import Observation

from .conftest import serve


def _policy(o: Observation) -> tuple[int, int]:
    return o.gx + 7, o.gy - 3


def _run(backend, seconds: float | None, logger: SessionLogger | None = None) -> list[tuple[int, int]]:
    out = []
    t0 = time.perf_counter()
    while True:
        if seconds is not None and time.perf_counter() - t0 > seconds:
            break
        if seconds is None and backend.exhausted:
            break
        r = backend.recv_latest(0.05)
        if r is None:
            continue
        t_arr, o = r
        x, y = backend.send_position(*_policy(o))
        out.append((x, y))
        if logger is not None:
            logger.log_packet(t_arr, o)
            logger.log_command(time.perf_counter_ns() // 1000, "P", x, y)
    return out


def test_log_then_replay_is_deterministic(tmp_path):
    log_dir = tmp_path / "session"
    with serve() as srv:
        b = TcpBackend("127.0.0.1", srv.port)
        b.connect()
        with SessionLogger(log_dir, meta={"host": "127.0.0.1", "port": srv.port}) as lg:
            live_cmds = _run(b, 0.3, lg)
            lg.set_meta(obs_mode=b.obs_mode, stats=b.stats())
        b.close()
    assert len(live_cmds) >= 20

    sess = read_session(log_dir)
    assert sess.packets.num_rows == len(live_cmds) == sess.commands.num_rows
    assert sess.meta["obs_mode"] == "abs_diff" and sess.meta["n_packets"] == len(live_cmds)
    t = sess.packets.column("t_arrival_us").to_pylist()
    assert t == sorted(t)

    r1 = ReplayBackend(log_dir)
    cmds1 = _run(r1, None)
    r2 = ReplayBackend(log_dir)
    cmds2 = _run(r2, None)
    assert cmds1 == cmds2 == live_cmds
    assert r1.packets == len(live_cmds) and r1.skipped == 0
    assert [o for _, o in ReplayBackend(log_dir).session.packet_rows()] == [
        Observation(*row) for row in zip(*[sess.packets.column(n).to_pylist() for n in ("gx", "gy", "f8", "f9", "ex", "ey")])
    ]
    assert r1.sent == r2.sent and r1.sent[0][1] == "P"
    assert r1.obs_mode == "abs_diff" and r1.stats()["logged_commands"] == len(live_cmds)


def test_replay_realtime_pacing(tmp_path):
    log_dir = tmp_path / "s"
    with SessionLogger(log_dir) as lg:
        for i in range(30):
            lg.log_packet(1_000_000 + i * 6500, (i, i, 0, 0, False, True))
    r = ReplayBackend(log_dir, realtime=True, speed=10.0)  # 30 × 6.5 ms → ≈20 ms wall
    t0 = time.perf_counter()
    got = _run(r, None)
    assert 0.01 < time.perf_counter() - t0 < 0.5
    assert r.packets == 30 and r.packets == r.skipped + len(got)
    assert got[-1] == (29 + 7, 29 - 3)
