# NOTES — CL-B: filter controllers B1–B5, delay estimator, Smith wrapper, grid harness

Files: `chase/classical/delay.py`, `filters.py`, `registry.py`, `eval_grid.py`, `scripts/tune_filters.py`,
`scripts/eval_classical.py`, `configs/classical_tuned.yaml`, `tests/classical/test_delay.py`, `test_filters.py`.
Results: `reports/classical.md` (+ `.json`); tuning audit trail in `configs/classical_tuned.yaml[_meta]`.

## What was built (and what changed vs. plans/03)

**Timing layer (`delay.py`)** — everything a real client can measure, nothing from the twin:
- `SnapshotClock`: distinct values of the packet green are the refresh instants (R̂ = median interval, 39 ms in
  the twin: the 36 ms threshold is checked once per 6.5 ms TX iteration). Sample timestamp
  `t_meas = t_arrival − R̂ − tick/2`. Empirically (twin tick log, `ideal`/`nominal`) this lands on the UI tick that
  *drew* the value (−0.15 ± 1.6 ms), which is the right convention because scoring also happens at tick instants:
  a continuous model through (t_tick, path[k]) pairs predicts the scored green exactly.
  Two things the first agent missed: the app's uninitialised `(0,0)` snapshot (any coordinate < 28 cannot be a
  green: the clip box inset) and the first value seen (unknown age) are **not samples** — feeding them produced a
  quadratic through `(0,0),(0,0),(41,68)`, a 2× velocity, a junction gate firing every sample and the 98 % Error %
  the resumed harness first showed. Repeat samples (unchanged for > 1.6 R̂) are only emitted for timed values.
  **Per-packet noise** (`obs_noise_sigma` ≤ 1 px in `harsh`, re-drawn on every packet) changes the reported value
  on almost every packet: a plain distinct-value detector then sees a "refresh" every 20 ms (R̂ 21–26 ms for a
  true 32–40) and turns every noisy packet into a mistimed sample — episodes with noise scored 40–75 % where
  noise-free ones scored 10 %. The clock therefore calibrates σ̂_noise from changes that arrive < `min_isi`
  (20 ms) after a refresh (surely noise; capped at 4 px so a missed refresh / junction cannot inflate it) and only
  accepts a change as a refresh when its jump exceeds 1 + 3·σ̂_noise px; with no noise the gate is 1 px and every
  change counts, so ideal / nominal are untouched. Residual cost at σ = 0.8 px: refreshes with < 4.6 px of motion
  (slow parts of a Speed-500 path) are picked up one refresh late, which is the remaining `harsh` (500, 100) gap.
- `DelayEstimator`: bytes 8–15 → the blue → which command is shown. A packet that first shows command *c* bounds
  its apply time to `(max(t_prev_pkt, t_send), t_pkt]`, so `d ∈ (lo, hi]`. d̂ = centre of the robust intersection
  (15 % / 85 % quantiles of lower / upper bounds) with σ_d = width/√12 when consistent, else median / 1.4826·MAD of
  the interval midpoints (a varying delay). **Per packet the send phase is locked to the packets and the intersection
  is the whole 6.5 ms window (d̂ ≈ 3.1 ms for a true 0.1 ms — an intrinsic ambiguity); on a 5.5 ms command clock the
  phase drifts and d̂ pins to 0.6 ± 0.5 ms (true 0.1) / 2.1 ± 0.9 (true 3.0).** Matching: the oldest not-yet-shown
  command with that value; several candidates (identical commands) or a value that also equals an already shown
  command give no delay sample but advance the in-flight count (identical commands carry no information but are
  "as good as applied"), the ±1 px dither re-arms on ambiguity and is disabled when 2T < 1.5 px (at (500, 10) a 1 px
  dither is a guaranteed miss). `stale_ms` = 60: no match for that long (idle jump to (0,0), lost commands) → assume
  everything landed, so an in-flight guard can never dead-lock a sender (the resumed harness dead-locked in
  `nominal`: 4 identical `(28,28)` commands → ambiguous → inflight stuck > 3 → no sends → idle jump → no match).
- `SmithWrapper`: the command is applied at `t_s + d` and stays for one send interval Δ, so it is scored at
  `t_s + d + U(0, Δ)`; the plan's `+ tick/2` aim was replaced by `+ aim_frac·Δ̂` (Δ̂ = measured send interval).
  Forecast at `n_delay_q × n_hold_q` (4 × 4 = 16, the plan's "~16 candidate horizons") quantile horizons →
  Gaussian mixture → `choose_target` maximises Σ w_k P_k(inside ±2T box) over integer candidates (rounded means ±1,
  tie-break toward the mixture mean). Continuous-time `F(Δt) = exp(AΔt)` / `Q(Δt)` for the 3- and 4-state chains.

**Predictors (`filters.py`)** — per axis, ms/px, duck-typed `reset(full) / update / forecast / p_hat / v_hat`:
B1 `lead` (order 1/2 finite differences), B2 `poly` (LSQ degree 2/3, window), B3 `abg` (steady-state CA gains on
a CT predict step), B4 `kalman_ca` / `kalman_cj` (shared covariance; `q_px` = position std growth per 39 ms sample,
or **`q_rel`** = the same as a fraction of the per-sample displacement |v̂|·39 ms — the right process noise scales
with the green's speed, 6 px/tick at N = 100 vs 1.2 at N = 500, so a per-profile knob in px cannot fit all cells;
`r_time_ms` adds (v̂·σ_t)² for the U(0, tick) sample-timing noise), B5 `imm` ({CA, CJ, CA-high} on a common 4-state,
moment-matched mixture). Predictors without a covariance use an EWMA innovation variance scaled by (H/Δt)²;
it is *kept* across junction restarts (it describes the measurement noise, not the path) — resetting it was the
second death spiral: restart → σ small → gate fires on the next sample → restart.

**Controller wrapper**: commands are top-left = ĝ + (Sg − 20), Sg = round_half_even(0.56·size), clipped to
[28, max(guess − 28, max green seen)] (`PaneEstimate`; the app clamps anyway, so a too-small box is the only way to
lose). Junction gate: innovation > max(gate_px + gate_ms·|v̂|, gate_sigma·σ_pred), never before 3 samples since the
last restart; `restart="midpoint"` seeds the restarted predictor with a constant-velocity point half-way (old motion
continued to the assumed junction instant) so the first post-junction velocity is a coarse estimate instead of 0.
Diagnostics: `horizon_ms, d_hat_ms, d_sigma_ms, v_hat_x/y, sigma_x/y, base_x/y, pred_x/y, n_junctions,
junction_age_ms, refresh_ms_hat, inflight, n_ambiguous, n_stale, send_interval_ms, two_t, sg`.

**Registry**: `make(name, profile=, tuned=, **kw)`; `spline` / `hedge` are resolved lazily from
`chase.classical.spline_ctrl` / `hedge` (a `make`/`build` function, a `SplineController`/`HedgeController` class, or a
class whose `name` matches) and skipped by `available()` when absent.

**Harness (`eval_grid.py`)**: private B = 1 loop on a `_RecordingTwin` (handlers wrapped, `chase/sim` untouched)
recording every scored tick (true green, blue, flag, active command seq). Send schedules: per packet, or a client
command clock (`command_clock_ms`: `advance_to(t_k)`, ingest the packets that arrived, `command(t_k)`), with an
in-flight guard (`max_inflight` = 1: skips a send while more than one command is pending — under a 5.5 ms clock
with a 6–8 ms RX floor a guard of 3 let the queue add 13–18 ms of delay, 1 keeps it at 2–6 ms and costs nothing
when the RX keeps up, `harsh` (500, 100) 22 → 19 % mean) that never keeps the
client silent > 20 ms (SPEC §4 idle event). Common random numbers: cell seed = base + cell index for every
controller; the timing realisation is identical as long as the send schedule is (the guard and the twin's
`client_delay_us()` draw consume RNG state, so a controller that skips differently sees a slightly different
realisation — the paths are identical regardless, they come from a separate per-env generator).
Error budget from the tick log: `junction ±5` / `transient ±20` (share of flagged ticks within that many ticks of a
path boundary; ±20 ≈ delay + one snapshot interval, where no causal filter knows the new velocity), and misses
split into `timing` (the active command was inside at the previous or next tick), `forecast` (inside at none) and
`dither/clip` (the controller's own integer ĝ was inside, the dithered / clamped command was not).

**Tuning (`scripts/tune_filters.py`)**: seeded random search (trial 0 = defaults), 24 trials per (filter,
profile), 4 cells (100,10) (200,50) (300,25) (500,100) × 6 paths on training seeds (1000 + cell), 5.5 ms clock,
objective = mean over cells of the mean Error %; per-filter spaces + shared knobs (`aim_frac`, `gate_px`,
`restart`, mixture 1×1 / 4×4). Written to `configs/classical_tuned.yaml` with the whole trial table in `_meta`.

## Deviations from the plan / caveats
- No `chase/envs/delay_est.py`, `smith.py`, `known_path.py` as separate files: the delay estimator and the Smith
  wrapper live in `delay.py` and are shared through `FilterController` (residual SAC gets them via `command()`).
- The plan's "d in green ticks" was dropped: the arrival clock is common to samples and applies, so d̂ in ms on that
  clock is what the forecast needs; the tick period is estimated separately by the snapshot clock (R̂) and the
  configured `tick_ms_guess` only enters the `tick/2` sample offset.
- Per-packet mode leaves an intrinsic ±3 ms delay ambiguity; the eval reports both schedules and the tuned
  `aim_frac` absorbs a constant bias. The live client should use the command clock.
- (500, 10) (2T = 0.8 px) needs the exact integer at the exact tick: no causal filter here passes it; the oracle's
  0 % is the floor, the spline-aware fit (CL-A) is the intended tool.
- Junction hedging (plans/10 B8) is not in this tier: the ±20-tick transient after a junction is a fixed cost for
  every filter here (see the `transient ±20` column); `hedge` plugs into the same registry.

## Results (`reports/classical.md`, 9 controllers × {ideal, nominal, harsh} × 5 cells × 2 schedules × 32 paths)

Best filter per cell, mean Error % (pass rate = paths < 1 %), 5.5 ms command clock / per packet:

| cell | ideal | nominal | harsh (one timing draw, see caveats) |
|---|---|---|---|
| (100, 10) | poly 7.2 / 7.5 | lead 8.3 / 7.6 | lead 14.3 / 13.4 |
| (200, 50) | lead 1.6 (28 %) / 1.6 (31 %) | lead 1.9 (25 %) / 2.0 (19 %) | abg 0.70 (66 %) / lead 0.71 (66 %) |
| (300, 25) | lead 1.2 (38 %) / 1.2 (38 %) | lead 1.2 (50 %) / 1.5 (38 %) | abg 0.90 (69 %) / lead 0.95 (59 %) |
| (500, 10) | abg 80 / 82 | abg 83 / 85 | abg 96 / 96 |
| (500, 100) | abg 1.6 (22 %) / 1.6 (25 %) | abg 2.2 (22 %) / 2.1 (25 %) | abg 21.7 / 8.2 |

Echo for reference: 32–69 % (ideal), 38–65 % (nominal), 56–98 % (harsh); (500, 10) ≈ 99 % for everything.

What the numbers say:
- The simple filters win: `lead` (order 1, i.e. constant velocity over the last two snapshots) and `abg` are the
  best or within noise of the best everywhere; the KF family is 1–3 points behind on the same cells and `kalman_cj`
  is clearly worse (the jerk state amplifies the U(0, tick) sample-timing noise over a 60–70 ms horizon). The
  IMM does not pay for itself: junctions are < 10 % of the flagged ticks (`junction ±5` column), the mid-path
  forecast error dominates.
- Error budget (nominal, clock): `transient ±20` = 30–85 % of the flagged ticks on the cells that are nearly
  solved ((300, 25): 83 % for lead) — the residual there is the post-junction transient, i.e. the hedge's job;
  on (100, 10) it is 50 % and the rest is mid-path forecast error (`forecast` 84 %, `timing` 16 %): 85 px of lead
  at 1.3 px/ms with a ±45 px box and 39 ms samples. `dither/clip` is 0–1 % everywhere.
- Delay: d̂ tracks the true send→apply delay within 0.5 ms on the clock (0.6 vs 0.1 nominal; 2.5 vs 2.9, 7.8 vs
  7.6, 8.4 vs 8.3 in harsh with queueing) and sits at the +3 ms midpoint bias per packet.
- (500, 10) (2T = 0.8 px) is out of reach for causal filters: 80–96 %.
- `spline` / `hedge` (CL-A, run through this harness as delivered): 8–31 % on nominal, i.e. behind the filters in
  this harness; see their own notes for their intended operating point.

Caveats:
- **One timing draw per cell**: the twin is reset once per cell and the 32 paths follow inside that episode, so
  for `harsh` (every timing item randomised per episode) a cell is a single draw of tick period, RX floor, noise,
  … — the harsh columns are one realisation each, not an average over the profile. `nominal` / `ideal` have fixed
  timing, so this only affects harsh. Follow-up: `n_episodes` per cell (reset the twin every k paths).
- Harsh (500, 100) on the clock (21.7 %) vs per packet (8.2 %): that draw has an RX floor of 8.3 ms, so a 5.5 ms
  clock queues (12 800 skipped sends, d = 8.3 ms) where the ≥ 8 ms packet period does not; a clock that adapts to
  the measured floor is the obvious follow-up (the env's `command_clock_ms` is a fixed period today).
- `echo` / `spline` / `hedge` expose no in-flight count, so in the main run the guard never withheld their sends and
  on the harsh clock their commands queued without bound (true delay 350–1400 ms, 90–100 % error): a harness
  artefact. `eval_grid` now gives such controllers a harness-side `DelayEstimator` (client-observable data only);
  the rerun of those rows is in `reports/classical_harsh_clock_guarded.md`.
