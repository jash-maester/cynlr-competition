# chase/live — NOTES_live (trained SAC on the live client)
## Design
- `LiveSacPolicy` (Controller protocol + `sent()` for the wire's CRLF dither + `attach_guard`) holds, for B = 1, the
  *same objects* as the env: `ControllerBank` with the base (tuned knobs of the training profile + `base_kw`),
  `ObsBuilder` + `build_features` attached to an env shim (same packet / command hooks), the frozen normaliser in
  float64 numpy (bit-identical to `RunningNormalizer.normalize`), the actor as frozen TorchScript of
  `scriptable_actor(None)` (eager fallback). `command()` keeps the env's order: obs (features read the base
  diagnostics, then the memoised `bank.command(t_send)`), actor, `rint(base + clip(a·scale_mult)·2T)` → inset box,
  `on_command`, `sync_base` (base delay log := command sent; again in `sent()`). Pure / gate mappings supported.
- In-flight guard: `ChaseEnv` now gates sends with an `AckGuard` whenever a clock is set, counting in-flight commands
  with the base's own estimator (`guard_inflight_source: auto`). The policy exposes it as `.delay`, so `run_live`'s
  `ControllerDriver` gates like the eval env; `policy.json` carries the guard settings (the `--max-inflight` /
  `--min-send-ms` defaults, `guard_obs` features supported).
- `from_run` resolves the config with the training code; `from_bundle` imports none of it (tested). `shadow_run`
  hooks the eval harness's `build_env_method("sac:…")` env: same packets, same `(t_now, t_send)` on each step the
  env's guard sends; `scripts/export_policy.py` runs it on every export (manifest `verify`, exit 1 on a mismatch).
- **Driver bug fixed:** `ControllerDriver` read `ctrl.delay` once, before `ctrl.reset()`. `reset()` rebuilds
  `FilterController.delay`, so the classical in-flight guard read a dead estimator (always 0): only the 5 ms floor
  acted (lead withheld ≈ 10 % of ticks, now ≈ 27 %). The driver now reads it on every send.

## Equivalence: identical commands (no ≤ 1 px tolerance needed)
- sanity4: 0 / 2976 sent commands differ (3000 steps, seed 100000, 24 withheld). Seed1 1M-step bundle: 0 / 1996 at
  export, 0 / 2996 in the benchmark. Random synthetic actors (residual; + delay features + `guard_obs`; pure;
  TorchScript and eager): 0 of at least 500 each (`tests/live`). Exact because normalisation stays in float64 numpy and
  `freeze` keeps the MLP numerics (self-check max |Δa| = 0). Before the guard was mirrored, they diverged at step 892.

## Latency (M2, nice 10, 5 training runs + an eval pool running: load avg 7 → 87, E-cores)
- 3000 commands: CPU time p50 1.01 / p99 1.50 ms; wall p50 1.01 ms, p99 1.7 ms (load 7) … 16 ms (load 87). Stage
  p50: **base `lead` 0.47 ms** (the classical lead has the same cost), obs + features 0.32, actor 0.04–0.11,
  normaliser 0.01, rest 0.08; `observe` 0.36–0.43 ms. A 1000-iteration Python loop took 44–53 µs during these runs.
  The < 1 ms target could not be shown here; SAC adds ≈ 0.5 ms to the base. `run_live` prints both on Windows.

## Stub comparison (20 s, nominal 200/50, seed 0, clock 5.5, guard on as in eval; 2 runs each, load avg 50–70)
| policy | flagged packets % | commands / withheld | send p50 ms | reconnects / late ticks |
|---|---|---|---|---|
| lead (tuned nominal) | 2.05, 2.35 | 2659 / 973, 2663 / 960 | 6.35, 6.34 | 0 / 3, 0 / 10 |
| SAC seed1 bundle | 3.57, 2.70 | 2623 / 988, 2619 / 1013 | 6.13, 6.12 | 0 / 7, 0 / 2 |
Only 8–11 paths, and the in-process stub shares the GIL under this load: a plumbing check, not a ranking. Sim (32
paths, seed 100000): SAC 1.77 % vs base 2.04 % with the guard, 1.68 vs 2.15 without it (pre-guard runs were trained
without it; `--max-inflight 1000000` reproduces that regime live).
