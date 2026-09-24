# NOTES — SIM-4 timing.py / sim_profiles.yaml and SIM-5 core.py (VecTwin, SingleTwin)

## Event loop design
- Continuous time, µs int64, B envs in lock-step. Three event sources per env: `t_ui` (next UI tick), `t_tx` (next TX
  iteration) and the RX loop (`t_rx_free` + command queue → next application, else an idle-timeout event). `_advance()`
  repeats: per env pick the earliest event (ties UI < RX < TX), run the three handlers on index subsets, until each
  env's next event is not before its next in-flight packet arrival (`next_packet`) or beyond `t_limit` (`advance_to`).
  No Python per-env loop except `_new_path` at path ends. cProfile is flat (~4.3 iterations per packet, ~30 numpy ops each).
- Commands: per-env FIFO ring buffer in *arrival* order (t_send + log-normal delay, forced monotonic like TCP). RX
  applies at `max(t_rx_free, t_arrival)` if before the idle deadline, then `t_rx_free = t_apply + rx_apply_floor`;
  otherwise the idle event fires (optional jump to (0,0)) and `t_rx_free += idle + floor`.
- Packets: per-env ring buffer of in-flight packets (TX time + delay, monotonic → head-of-line blocking like TCP);
  drops skip the push, duplicates push twice. `next_packet` pops the head and sets `t_now` to its arrival.
- Snapshot (SPEC §5): at each TX iteration, if `t_tx - t_snap_last >= refresh` then `snap_prev ← snap_cur ← green`;
  the packet carries `snap_prev` (+ rounded Gaussian noise if `obs_noise_sigma > 0`); flags are fresh.
- UI tick: end test `idx > last` (`>=` when `end_test_strict` is false) forward, `idx <= 0` backward. A normal tick
  draws `clip(round_half_even(path[idx]))`, scores with `bounds.flags` (strictness per env), `ticks += 1`. The end tick
  draws nothing, resets `err_cnt/ticks`, increments `path_id` (also on every Learning reversal) and either regenerates
  (Testing: `generate_path(rng, last_green, n_next)`, next tick after `junction_extra_ticks` periods) or flips `fwd`
  (Learning: next tick after one period). `junction[b]` = the last tick was the first drawn tick of a path/pass.
- `applied_log` chunks (`APPLIED_DTYPE`): env, seq (returned by `send_command`), kind, path_id, idx = index of the green
  displayed at apply time, ticks since path start, t_apply_us; `drain_applied_log()` returns and clears them.
- `send_command(t_send_us)`: `t_send_us` must already include client compute (`client_delay_us()` draws the profile's).
- `oracle_target(t)` = `green_at(t) + sg − sb`; `green_at` extrapolates from the scheduled next tick with the nominal
  period (later jitter/stalls unknown) and holds the last point beyond the current path's end.
- SingleTwin: `advance_to(t)` runs events ≤ t, discards in-flight packets (the server sends `packet_fields()` itself).

## Deviations / interpretations
- UI tick nominal = 5.5 ms (SPEC §8 / spec.yaml), not the 6.0 ms of the plans/02 table.
- Profiles carry two extra keys read by VecTwin, not TimingParams: `pane_random`, `fixed_phase`. `ideal` has
  `rx_idle_jump: false` so tests can hold the blue without streaming; all other profiles keep the SPEC nominal (on).
- Junction pause: first tick of the new path comes `junction_extra_ticks` periods after the end tick (nominal 1 → the
  gap between the last drawn point and the first new one is two periods: end tick + fit ≈ 7 ms).
- Learning + strict end test leaves idx = last + 1 at reversal (LabVIEW would show a default (L,T) once); the twin clips
  idx to `last`, so the last point is shown twice. 3N−2 points are drawn per path (idx starts at 1).
- A 'C' speed change updates the tolerance at once and (if `tcp_speed_regenerates`) N of the *next* path only. Command
  queue overflow (cap 256) drops the oldest and counts it (`n_cmds_overflow`); in-flight packet cap 128.

## Benchmark (scripts/bench_twin.py, one random command per packet, Apple-silicon Mac, numpy 2.5)
ideal B=64: 2.6e5 pkt/s, B=256: 6.1e5 · nominal 1.4e5 / 3.8e5 · harsh 1.0e5 / 2.5e5 (target ≥ 2e4 at B=64).
