# NOTES — MVS gate: live client for any classical controller, Windows day-one package, harness guard fix (2026-09-25)
Files: `scripts/run_live.py` (`--policy controller`), `scripts/sysid.py`, `scripts/fit_profile.py`, `WINDOWS_README.md`, `chase/classical/eval_grid.py`
(`AckGuard`, default fallback guard), `harness.py` (same fallback), `tests/net/test_run_live_controller.py`. Stub session logs: `runs/live_mvs/{lead,abg,hedge,echo}`.
## What was built
- **`run_live.py --policy controller --controller NAME`**: `registry.make` with the tuned knobs of `--tuned-cell PROFILE[,SPEED,SIZE]` (the yaml is keyed by
  profile only; speed/size fill `--speed/--size` and the `ControllerConfig`), `observe()` on every received packet, `command(t)` per packet or on
  `--command-clock` (select() timeout = time to the next tick; a tick missed by a whole period is resynchronised and counted `late`), one `C` frame at
  start, `SessionLogger` for packets + commands + stats. `--obs-mode auto` starts as `abs_diff` and re-initialises the controller if the backend detects `blue_pos`.
- **Generic in-flight guard** (`eval_grid.AckGuard`, shared by client and harnesses): no send while > `--max-inflight` (1) commands are unacknowledged — the
  controller's own `delay.inflight` when it has one (the filters), else acknowledgements from bytes 8–15 — plus a `--min-send-ms` (5) rate floor and a
  `--max-idle-ms` (20) cap (the app's 30 ms idle event never fires). Ack rule: the OLDEST unacknowledged command with the shown value is the applied one;
  if an acknowledged command has the same value the count advances at most one per packet (a queue of repeats drains at the RX rate, not all at once).
- **Error % proxy**: flagged packets / packets since the path start, boundaries from `diagnostics()['n_junctions']` (else a green jump > `--jump-px`); the
  stub's ground-truth Error % of the current path is printed beside it, plus the mean numeric diagnostics.
- **`sysid.py`** (passive / step / idle implemented; tolerance / rate / cspeed run their schedule + log, analysis TODO) and **`fit_profile.py`** (fits
  tx_period, tx_jitter_sigma, tx_snapshot_refresh, obs_abs_diff, rx_idle_jump; ui_tick, RX-floor vs network split, stalls, strictness TODO) → writes or
  replaces the `windows:` block of `configs/sim_profiles.yaml`, rest untouched. Stub dry run: tx_period 6.51 ms (true 6.5), refresh 39.0 ms, abs_diff
  10/10 steps, idle jump after 44 ms.
## Stub measurements (nominal, (200, 50), 5.5 ms clock, 20 s ≈ 3 080 packets, 0 reconnects)
| controller | commands (withheld) | send p50 ms | flagged packets | proxy over 9 paths: mean / pass | late ticks |
|---|---|---|---|---|---|
| lead | 2950 (686) | 5.8 | **1.7 %** | 6.5 % (first path 44 %, then 0–8 %) / 56 % | 0 |
| abg | 2936 (700) | 5.8 | **2.2 %** | 8.9 % / 11 % | 0 |
| hedge | 2409 (679) | 6.7 | 9.3 % | 23.7 % / 0 % | 299 (10 %) |
| echo (reference) | 2829 (807) | 6.2 | 39.6 % | no junction events → one "path" | 0 |
Grid reference (`reports/classical.md`, same cell, 32 paths): lead 1.9 %, abg 2.0 %, hedge 16.5 %, echo 39 %. The in-process test (`lead`, 3 s) asserts the
5.5 ms clock rate, no reconnects, the rate floor in the log, and the `echo` ack-guard throttle.
## Harness guard (task 2)
Before: `eval_grid`'s `DelayEstimator` fallback marked a whole queue of identical commands landed on the first match; `harness.py` had no fallback. Both now
default to `AckGuard`; controllers with their own count are untouched (`lead` harsh/5.5 ms rows re-ran bit-identical). Re-run (harsh, 5.5 ms, 32 paths, cells
(100,10)/(200,50)/(300,25)/(500,10)/(500,100)): echo 96→66 / 99→9.4 / 97→18 / 100→99.7 / 100→75.5 %, spline 90→33 / 98→18 / 96→11 / 100→98.8 / 100→35 %,
hedge 90→29 / 98→24 / 97→9.9 / 100→98.7 / 100→34 %; true delay 1–8 ms instead of 0.35–1.4 s. Spliced into `reports/classical.md` + `.json` (caveat
rewritten); `reports/classical_harsh_clock_guarded.md` is superseded.
## Known limitations
- hedge's `command()` is too slow for a 5.5 ms clock in real time (10 % late ticks, skipped packets); on the twin its harsh (200, 50) delay is still 30 ms
  (its own dithered ping-pong keeps some acks ambiguous). Use lead / abg live.
- The proxy counts packets, not UI ticks; echo/hold expose no junctions and real paths are position-continuous (the jump fallback rarely fires): the app's
  own Error % is the authoritative number. `recv_latest` feeds only the newest frame (older ones count as skipped). `sysid` tolerance / rate / cspeed
  analyses and `fit_profile` ui_tick / RX-network split are TODO.
