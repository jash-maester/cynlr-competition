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

## jpf-family variants (2026-09-26): blend-gate, residual on jpf / jpf_sa, pure DR
- **Blend** (`action_mode: blend`, act_dim 3): the bank's `expose_lead` is switched on, `command()` maps with
  `chase.rl.blend.blend_command(lead_commands(bank, c_jpf), c_jpf, a, 2T, blend.scale_mult, lo, clip_hi)` (no
  `residual.scale_mult` pre-multiplication, as the harness), `sync_base` logs the blended command; `diagnostics()`
  adds `blend_g` / `blend_in_window`. `policy.json` carries `blend` (BlendConfig).
- **Profile-aware bases** (`jpf`, `jpf_sa`, `lead_sa`) took `registry.make(name, **knobs)` before: no `profile` /
  `tuned`, so jpf's internal lead ran with lead's *default* knobs (aim_frac 0.5 vs the tuned 0.7) — a silent
  divergence from training. The spec now freezes the tuned table (`tuned_table`: every controller, the tuned profile
  + nominal) and the bank is built exactly as `make_base_factory` (`registry.make(name, profile, tuned=table, **kw)`).
  Old bundles (no `tuned_table`) keep the old path (exact for `lead`).
- **Diagnostics cache**: the live bank gets `install_diag_cache` like `build_env` (jpf's growing `cmd_ms` medians are
  swapped out; `diagnostics()` reads the cached dict of the command, so the driver's per-send diagnostics cost ~0).
- **Blend env clip box**: `chase/rl/blend.py` still clipped to the fixed `env.box_hi` (the clip-box fix c0cc2e2 missed
  that hook); fixed to `env.clip_hi()`, live uses the same growing edge.
- **Training cell mix**: `train_cell.cells` / `profile_mix` recorded; `run_live` warns out-of-distribution only
  outside the trained cells.

| run (latest.pt) | mode / base | commands compared | differing | command p50 / p99 (µs) |
|---|---|---|---|---|
| blend_jpf_dr_pmix_smix_seed1_d4ec48 | blend / jpf | 1985 | 0 | 1657 / 4199 |
| blend_jpf_sa_dr2_pmix_smix_seed1_5fa555 | blend / jpf_sa | 1970 | 0 | 1821 / 4205 |
| residual_jpf_sa_dr2_pmix_smix_seed0_e779b1 | residual / jpf_sa | 1974 | 0 | 1799 / 4158 |
| residual_jpf_dr_pmix_smix_seed0_989f4d | residual / jpf | 1985 | 0 | 1569 / 3818 |
| pure_dr2_pmix_smix_seed0_3a9c7a | pure | 1979 | 0 | 472 / 799 |

`from_run`, twin seed 100000, nominal, (200, 50), 2000 steps, `nice 19` next to 5 training runs (load ≈ 17). Also 0
differing on s_heavy (100, 10), harsh (300, 25) and realistic (200, 50) for both blends and residual-on-jpf_sa
(1230–1500 commands each, jpf window open on 1–10 % of commands), and on the exported bundles (1470–1485 each).
Stage p50: base 0.6 ms (jpf; p99 2.8–3.0 ms, the particle filter in the window), obs + features 0.7–0.9 ms (flag/blue,
jpf / stall blocks), actor 0.13 ms, normaliser 0.01 ms. The jpf-family policies cost ≈ 3.5× the pure one.
