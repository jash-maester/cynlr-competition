# Networking notes (SIM-6 stub server + TCP backend, SIM-7 logging + replay)

## What is where
- `chase/sim/server.py` — asyncio stub of the app's RX/TX loops on a `TwinLike` + wall clock (twin time = µs since
  start). `StubServer` (async), `run_stub_server()` (blocking), `StubServerThread` (tests, `run_live --backend stub`),
  CLI `python -m chase.sim.server --profile nominal` (SingleTwin if `chase.sim.core` imports, else FakeTwin; `--fake`).
- `chase/sim/fake_twin.py` — `TwinLike` Protocol + `FakeTwin` (line/circle green, SPEC §3 box, stale snapshot, clamp,
  `commands`/`raw_commands`/`configs` bookkeeping). Constants come from `configs/spec.yaml` with built-in fallbacks.
- `chase/envs/backends/tcp.py` — `TcpBackend` (+ `dither_xy`, `payload_has_crlf`); `replay.py` — `ReplayBackend`;
  `chase/logging.py` — `SessionLogger` / `read_session` (parquet + meta.json); `scripts/run_live.py` — event loop.

## RX emulation choices (SPEC §4)
- `_CrlfReader` emulates LabVIEW `TCP Read` CRLF mode on a StreamReader: returns at the first CRLF (bytes after it are
  pushed back and become the next header) or at `n` bytes; a timeout returns the partial data (error 56 semantics).
- Partial payload (timeout or CRLF-inside-payload) is Type-Cast as-is: first 8/12 bytes, **zero-padded** if short (🟡;
  SPEC says "garbage/zero"). Counted in `stats.short_payloads`. The undithered (3338, y) frame therefore yields
  x=3338, y=0 + a "bad command" flush on the next iteration — that is what the dither test checks.
- Idle timeout with idle_jump → `twin.apply_command(0, 0)` (the twin clamps; `raw_commands` keeps the (0,0)). A partial
  header at timeout is consumed and counted (`partial_headers`), then also treated as the idle event.
- Dispatch is on byte 0 only (a header without CRLF still dispatches), bad header → immediate-mode read ≤ 2000 B.
- Apply floor = `asyncio.sleep(5 ms)` after every iteration (header wait + payload + apply + poll), as in the app.

## TX / client choices
- TX schedule is wall-clock `t_next += period (+ N(0, jitter))`; `tx_period_ms=None` follows `twin.next_tx_time_us`;
  first packet immediately on connect; `tx_late_us_max` = scheduler overshoot (≈10 ms once at connect, then ≪ 1 ms).
- `TcpBackend.recv_latest(timeout_s)` = one `select()` + drain loop; `t_arrival_us` is taken right after select.
  Inter-arrival stats are per returned frame (so a drained burst counts once).
- obs_mode votes: a frame votes "blue_pos" if (f8,f9) equals one of the last 8 commands, "abs_diff" if it equals
  (|gx−cx|, |gy−cy|) for one of them; ambiguous frames abstain; mode declared at ≥ 4 votes and a 3:1 margin.
- The dither picks the nearest of (0,±1), (±1,0), (±1,±1), (0,±2) whose 8 payload bytes contain no `0D 0A`
  (covers CRLF inside x, inside y, or spanning x[3]/y[0]).
- The client streams one `P` per received packet (SPEC §8), not only on new greens (the 30 ms idle rule needs it).
- Replay: default mode delivers exactly one logged packet per `recv_latest()` regardless of wall time (deterministic);
  `realtime=True` paces on the logged arrival times and applies drain-to-latest. Command log `a, b` are float64
  (P: x, y exact; C: speed, size).

## Measured (localhost, Apple M2, echo policy, `run_live.py --backend stub`)
- FakeTwin, 2 s: 154.3 Hz, inter-arrival p50 6.50 ms / p95 6.65 ms / max 7.1 ms, 0 skipped, 0 reconnects.
- SingleTwin (nominal), 5 s: 154.0 Hz, p50 6.52 ms / p95 7.31 ms / p99 7.72 ms / max 8.7 ms, 771 packets, 771 commands.
- obs_mode is declared `abs_diff` within the first ~5 packets. `tests/net` (15 tests) runs in ≈ 3 s.
