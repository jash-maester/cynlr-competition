# NOTES — chase/envs (SIM-5 env layer: ChaseEnv, obs, reward alignment, collectors, policies; ENV-2 command clock + controllers; in-flight guard)

## What is where
- `backends/sim.py` `RecordingTwin(VecTwin)` wraps `_ui_tick/_rx_step/_tx_step/_pq_push/next_packet` to record one record
  per **scored UI tick** (env, active 'P' seq, path_id, ticks, flag, true centre dx/dy), the global tick at which every
  'P' was applied and the snapshot tick of every packet; `chase/sim/*` untouched. `packets_until(t)` = `VecTwin.advance_to(t)`
  + pop every queued packet with arrival ≤ t as `(mask, Packet)` batches in arrival order (later ones stay queued).
  `SimBackend` = reset / next_packet / packets_until / send_position / send_config / client_delay_us / drain / pending_cmds.
- `obs.py` `ObsBuilder` (56 features + extras, `feature_names()`) · `chase_env.py` `ChaseEnv`, `EnvConfig` (`configs/env_default.yaml`)
  · `controllers.py` `ControllerBank`, `residual_base_from_controllers`, `diagnostics_features` · `reward.py` · `collector.py`
  · `policies.py` · `scripts/eval_policy.py` (`--table`, `--command-clock [MS]`, `--controller NAME`).

## Step semantics
- Packet-driven (`command_clock_ms: null`, default): one step = one packet; one 'P' at `t_send = t_arrival + client_delay_us()`.
- **Command clock** (`command_clock_ms = period`): one step = one slot `t_k = t_0 + k·period` (+ Gaussian `command_clock_jitter_ms`,
  non-accumulating, kept causal: `t_k > max(t_{k-1}, t_send_{k-1})`), `t_0` = arrival of the first packet after connect.
  `step(a)` sends exactly one 'P' at `t_k + client_compute`, then `packets_until(t_{k+1})` ingests every packet that arrived
  at or before the next slot in arrival order (0, 1 or 2 per env at 6.5 ms TX / 5.5 ms slots; `info["n_pkt_step"]`); the obs
  reflects the newest packet and ages are relative to the slot (`ObsBuilder.set_now`). Steps are still lock-step over B envs.
- `truncated` = path_id changed, `terminated` = False, no mid-stream resets; `reset(seed)` rebuilds the twin and sends the 'C'.
- **Controller mode** (`action_mode="controller"`, `controllers=` a list of B `chase.classical.base.Controller`, a class or a
  zero-arg factory): `ControllerBank.reset(ControllerConfig(speed, size, **controller_kw))` at reset, `observe(t_arr, gx, gy,
  |dx|, |dy|, ex, ey)` on every ingested packet (bytes 8–15 converted to `abs_diff` semantics by the obs builder's vote),
  `command(t_send)` once per send instant (memoised, so `base_scale()` may be re-queried); the step action is ignored.
  `residual_base_from_controllers(ctrls | bank | factory, B)` → `base_fn` for `action_mode="residual"` whose `.bank` the env
  adopts (same object, so it keeps feeding `observe`): residual SAC around any controller with scale 2T. `diag_keys` appends
  `controller.diagnostics()[key]` (missing / non-numeric / NaN → 0) after the user's `extra_features`; `feature_names()` = `diag_<key>`.
- Credit alignment: reward of command k = mean over ticks whose active seq is k (UI < RX tie rule), final once a later 'P' is
  applied; zero-tick commands inherit the next scored command's reward with `n_ticks = 0`. Proxy reward removes the known
  top-left offset of a perfect blue. Distinct snapshots need ≥ `min_isi_ms` (28); junction = jump > 4·v_ref or turn > 60°.
- **In-flight guard (2026-09-25, fixes wf4's invalid harsh rows).** `inflight_guard` (default: ON whenever
  `command_clock_ms` is set, OFF packet-driven; `max_inflight` 1, `min_send_ms` 5.0) gives every env the deployed
  client's `chase.classical.eval_grid.AckGuard` (imported, not re-implemented): packets are fed to it raw with the
  per-env bytes 8–15 semantics of the obs builder's vote (a switch resets it, as `run_live`'s `set_obs_mode`), and at
  each observation instant `may_send(t_send, inflight=own)` decides the coming step's send, where `own` is, in
  `action_mode: controller`, the controller's own `delay.inflight` when it has one (`guard_inflight_source:
  controller`, the default — exactly what `run_live.ControllerDriver` / `eval_grid.run_cell` pass) and the
  AckGuard's packet acknowledgements otherwise — oracle, pure/gate SAC, controllers without an estimator, and
  **residual** SAC (the command sent is base + residual, not the base's own dithered command: with the base's synced
  estimator the harsh (300, 25) backlog reached 17–22 for two SAC seeds, with the acks ≤ 4). `auto` = the base's own
  count in every mode (the interim default for an hour on 2026-09-25; `chase/live/sac_policy.py` mirrors it for
  configs that set it), `ack` = the acks everywhere. Never the twin's queue.
  A **withheld** step sends no 'P' (the previous command stays active; `info["cmd"]` = that command), the obs
  builder's command ring and the delay features skip it (`on_command(..., mask)`), the bank does not call the
  controllers (`ControllerBank.set_hold`: like the deployed client, `command()` only runs for a real send, so the
  lead's own log never holds a phantom command), and `RewardAligner.register(..., withheld)` credits it to the last
  command sent: it inherits that command's final reward with `n_ticks = 0` (or, if that command itself was never
  active, the next scored one's). `info`: `withheld` (bool per env), `guard_inflight` (the count the guard used),
  `backlog` (= `pending_cmds`, the app's command queue `cq_count`, ground truth, monitoring only) and `pkt_queue`
  (`pq_count`: packets sent by the app not yet ingested — *not* the command backlog). `env.n_withheld`,
  `env.guard_diagnostics()`. `guard_obs: true` appends (in-flight / (max_inflight + 1), will-send) to the obs;
  default off so SAC checkpoints trained before the guard keep their obs dim (all wf4 runs load and evaluate).
- Guard measurements (B = 8, seeds 100000/100001, 5–6 k steps, 5.5 ms clock): **harsh** oracle (200, 50) 69–73 % →
  **0.9–3.8 %**, lead 69 % → 5.5 %, (100, 10) oracle 75 % → 3.0 %; app backlog max 256 (queue cap) → 2; the guard
  withholds ~20 % of the slots (RX floor 5–8 ms vs 5.5 ms slots). **nominal**: oracle 0.00 % either way (withholds
  0.7–1.1 % of slots), lead (paired per path, 104–152 paths) Δ +0.06 [−0.13, +0.24] at (200, 50) and −0.14
  [−0.28, −0.00] at (300, 25), withholding 0.2 % of slots (client-compute spikes hit the 5 ms rate floor).
- Cost: residual-lead SAC env (B = 32, nominal, obs dim 104 with or without the guard) 2.37 k → 2.32 k steps/s.
- Guard limitation (AckGuard as deployed, not an env artefact): with the ack-only count a queue of *identical*
  commands is drained one per packet (AckGuard docstring); when a harsh env draws a TX period below its RX floor and
  the oracle holds a still target, the count runs ahead of the app and the backlog briefly reaches 3–5 (≈ 0.07 % of
  env-steps at seed 100000; `test_ack_only_guard_bounds_the_oracle_backlog_in_harsh`). Controllers with their own
  estimator (lead: dithers repeats) stay ≤ max_inflight + 1 over 5 k harsh steps (`test_guard.py`).
- Tests changed by the guard (default behaviour changed on purpose — deployment always has it): the clock-mechanics
  tests that assert *one 'P' per slot* (`test_clock.py` period 3.0 / 5.5 / 20 ms, `test_controller.py` clock 5.5) and
  the exact ideal (500, 10) oracle now pass `inflight_guard=False` explicitly (the guard legitimately holds slots
  back: 3 ms is below its 5 ms rate floor, and an ack arrives up to ~2 slots after a send, so even ideal withholds
  ~1–3 % at N = 500; the guarded oracle is asserted separately, median < 1 %); the "4 ms clock backs the queue up"
  test is now explicitly unguarded plus a guarded twin that stays ≤ 2; `test_harness` no longer expects
  `n_skipped == 0` in the env route and compares `env:lead` with `base:` on paths / mean instead of bit-identity (the
  residual route's `sync_base_commands` rewrites the base's log with the box-clipped command, `env:lead` does not;
  their delay estimators then withhold different slots).
- Oracle: `oracle_base(state)` = `twin.oracle_target` at the first tick strictly after `max(t_rx_free, t_send + net_median)`;
  exact via `action_mode="residual", base_fn=oracle_base` (a = 0) — `eval_policy.py --policy oracle`.

## Command-clock measurements: oracle at (500, 10), 32 paths / 8 envs, seed 100000 (`pending` = app RX queue backlog per env,
## ground truth `info["pending_cmds"]`, mean over the second half of the run / max over the run)
| profile | clock | mean % | p95 % | pass | pending mean / max |
|---|---|---|---|---|---|
| ideal | packet (6.5 ms) | 13.69 | 18.22 | 0 % | 0 / 0 |
| ideal | 5.0 ms | 1.07 | 6.04 | 72 % | 0 / 0 |
| ideal | **5.5 ms** | **1.07** | 6.04 | 72 % | 0 / 0 |
| ideal | 6.0 ms | 7.95 | 12.95 | 0 % | 0 / 0 |
| nominal | packet | 15.72 | 22.19 | 0 % | 0.01 / 3 |
| nominal | 5.0 ms | 72.76 | 99.21 | 3 % | **2.30 / 4** |
| nominal | 5.2 / 5.3 ms | 5.50 / 4.39 | 13.6 / 13.2 | 6 / 9 % | 0.05 / 0.02 |
| nominal | **5.5 ms** | **4.88** | 12.15 | 0 % | 0.03 / 3 |
| nominal | 5.8 / 6.0 ms | 7.18 / 9.65 | 14.2 / 15.8 | 0 % | 0.02 / 0.01 |
- Ideal 5.5 ms: the remaining 1.07 % is entirely **app-side clamp**: every env's first path starts at the pane corner (green held
  at (28, 28) for ~90 ticks) and some paths run through the 14-px band next to the left/top edge, where the on-target blue
  top-left (green + Sg − Sb = green − 14) is below the clamp margin and no policy can reach it (dx, dy = −7 constant in the
  tick log); outside those bands the residual is 0.03 % (one unknowable first tick per path, 1/1498). Median later path = 0.00 %.
- 5.0 ms is *at* the 5 ms RX apply floor: in nominal the backlog random-walks to 2–4 pending commands and every command is applied
  2–4 slots late (73 %); 4.0 ms grows it without bound (test). ≥ 6 ms skips one tick in 12 (8 %). **Default pick: 5.5 ms** (one
  command per nominal tick, queue empty, `SAFE_COMMAND_CLOCK_MS` in `eval_policy.py`); 5.3 ms is marginally better in nominal
  (4.4 %) but sits 0.3 ms from the floor. The nominal residual (≈ 5 %) is tick jitter σ 0.3 ms + net log-σ 0.3 + 0.1 % stalls
  moving ticks across the fixed slot phase — a phase-locked / adaptive clock is a classical-tier item.
- Throughput (B = 8, oracle): 17k steps/s ideal / 10k nominal on the clock vs 16k / 11k packet-driven (a 5.5 ms slot ≈ 0.85 packets).

## Eval on the 5.5 ms clock (`eval_policy.py --table --command-clock`, 32 paths / 8 envs; packet-driven table in git history)
| profile | speed | size | echo mean | echo p95 | echo pass | oracle mean | oracle p95 | oracle pass |
|---|---|---|---|---|---|---|---|---|
| ideal | 100 | 10 | 62.02 | 90.39 | 0 % | 0.00 | 0.00 | 100 % |
| ideal | 200 | 50 | 36.59 | 67.60 | 6 % | 0.00 | 0.00 | 100 % |
| ideal | 500 | 10 | 99.65 | 100.00 | 0 % | 1.07 | 6.04 | 72 % |
| nominal | 100 | 10 | 70.86 | 92.37 | 0 % | 0.00 | 0.00 | 100 % |
| nominal | 200 | 50 | 45.35 | 74.02 | 0 % | 0.00 | 0.00 | 100 % |
| nominal | 500 | 10 | 99.92 | 100.00 | 0 % | 4.88 | 12.15 | 0 % |
- Packet-driven (git history): oracle 0.00 % on the wide cells, 13.69 / 15.72 % at (500, 10) — the one-'P'-per-6.5-ms floor
  the command clock removes. `--controller echo` reproduces the echo column bit-for-bit (test).
- Harsh: `rx_apply_floor` 5–8 ms can exceed the TX period → without a guard the queue backs up (≈ 86 pending after
  2000 packet steps; unbounded on the 5.5 ms clock, wf4's invalid harsh rows) — the in-flight guard (above, default on
  the command clock) bounds it. Throughput packet-driven (M2, B = 32, echo): ideal 60k · nominal 37k · harsh 26k.
