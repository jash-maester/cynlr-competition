# chase/rl — NOTES_residual (RS-1 residual SAC, `scripts/train_sac.py`, first training runs)

## What is where
- `chase/rl/residual.py` — `EnvSpec` (the `env` section: profile / curriculum / cell / clock / action_mode / base /
  reward_mode / features), `ResidualConfig` (`scale_mult`, `l2_penalty`, `warm_noise`, `init_std`),
  `ChaseTrainConfig` (core `TrainConfig` + `warm_mode`, `eval_envs/eval_paths/final_eval_paths`, `wall_budget_s`,
  `threads`), `build_env` (ChaseEnv + base controller bank + extra features), `PenalisedBuffer` (L2 on |a|²),
  `critic_update` (critic + Polyak only, for the warm-start), `evaluate_error` (per-path Error % mean / p95 / pass),
  `ChaseTrainer` (the loop), `append_registry` / `config_hash` / `git_commit`.
- `chase/rl/features.py` — `ExtraFeatures`: flag history (last 16 packets' ex / ey), transition ages + run lengths,
  scaled base-controller diagnostics, base lead `(base − green − (Sg−20)) / v_ref`.  48 extra features by default
  (obs_dim 56 + 48 = 104); pure mode uses 36 (no base features).
- `scripts/train_sac.py` — YAML (`configs/sac_default.yaml` ⊕ `--config`) + `--set section.key=value` + shortcuts;
  `--dry-run` (200 steps, `runs/dryrun/`, no registry row).  Outputs `runs/<run_id>/{config.yaml, meta.json,
  train.csv, eval.csv, events.*, best.pt, latest.pt, actor_scripted.pt, summary.json}` + a row in `runs/registry.csv`.
- `configs/sac_residual.yaml` (residual on `lead`), `configs/sac_pure.yaml` (A1 ablation).
- `tests/rl/test_residual.py` — zero-init == base (200 steps, identical commands), features, critic-only update,
  2k-step aligned + proxy loops (updates, no NaNs, logs / checkpoints), registry, curriculum parsing.

## Design (plans/05 A2, plans/10 B1–B6) and deviations
- **Policy**: `cmd = base(t) + a · scale_mult · 2T`, `a ∈ [−1, 1]²`; the env's residual scale is 2T (box half-width),
  `scale_mult ≤ 1` shrinks it by scaling the action before the env.  `scale_mult > 1` would need the env to accept a
  scale (or `command_from_action` to be overridden): not needed so far, documented instead of hacked.
  The plan's "ramp α 0 → 1" is not implemented: with the zero-init actor + small `init_std` + target entropy −4 the
  effective correction starts at 0 and grows only as the critic asks for it, which is the same safety property.
- **Zero-init**: `actor_last_layer_zero_init: true` (weights and μ bias = 0) and `init_std` sets the log-σ bias
  (0.1 → exploration ≈ 10 % of 2T at the start).  Deterministic action is exactly 0 → commands identical to the
  base (test).  The observation normaliser cannot change this (the output layer is zero).
- **Critic warm-start** (`warm_mode: base`, `warmup_steps`): a = 0 + N(0, `warm_noise`) drives the env, transitions
  are stored, and only the critic + target are updated (`critic_update`; `SAC.update` has no actor-freeze switch and
  `sac.py` was out of scope).  The actor is untouched, so the periodic evals during the warm-start equal the base.
  `warm_mode: uniform` (pure SAC) = the core's uniform-random warm-up without updates.
- **Target entropy −4** (2-D): for a tanh-Gaussian this is a pre-tanh σ ≈ 0.03 → ≈ 3 % of 2T at the target;
  `init_alpha 0.05` so the entropy bonus does not blow the zero-init policy up in the first updates.
- **L2 penalty** on |a|²: subtracted from the (aligned or proxy) reward at insertion (`PenalisedBuffer`), so both
  collectors get it for free.  Default 0 (the sanity run showed no need; knob for the ablation).
- **Rewards**: `reward_mode: aligned` → `AlignedCollector` (credit-aligned per command, arrives ~8–14 steps late,
  batched over envs); `proxy` → `ProxyCollector` (current packet).  `done` is always 0 (continuing task), γ 0.9.
- **Eval** = the app's metric: deterministic policy, frozen normaliser, `eval_envs` envs from `reset(eval_seed)`
  (100000, never a training seed) until `eval_paths` paths completed: mean / p95 Error % and pass rate (< 1 %).
  Final eval on `eval_seed + 1` with `final_eval_paths`.  `best.pt` = lowest periodic mean.  The first path of every
  env starts at the pane corner (green held ~90 ticks) and is included, like `eval_policy.py` / `reports/classical.md`.
  The base is evaluated on the same env / seed at the start (`[base]` line, `summary.json["base_eval"]`, registry
  `base_*` columns) — with common random numbers the residual − base difference is paired.
- **Curriculum**: `env.curriculum: [{profile: ideal, until: N}, {profile: nominal}]` rebuilds the train + eval envs
  (new base controllers with the profile's tuned knobs) at the threshold; the buffer keeps the old transitions.
  `env.speed / size` lists are sampled per env at reset; since paths run continuously, `reset_every_steps > 0` makes
  the resampling happen (the aligned collector's pending rewards at a reset are dropped).
- **Env not modified**.  Two things worked around in `chase/rl`: (1) per-packet flag history needs a packet hook —
  `ExtraFeatures.attach` wraps `env.obs_builder.on_packet` / `reset` on the instance; a clean env change would be an
  `on_packet` callback list in `ObsBuilder`.  (2) diagnostics through the env's `diag_keys` are clipped at ±100 by the
  obs builder (e.g. `junction_age_ms` = 1e6 when none) — `features.py` reads `env.bank.diagnostics` itself and scales
  per key (`DIAG_SCALES`).  Calling `bank.command(t_send)` from the feature hook is safe: it is memoised per send
  instant, so the controller still sees exactly one `command` call per step.

## Throughput (Apple M2, CPU)
- Env alone with per-env `lead` controllers, 5.5 ms clock, a = 0: **4.3–4.5k env-steps/s at B = 32** (0.23 ms per
  command; the controller is Python), 3.4k at B = 8.  So B = 32 (the Python per-command cost is amortised no
  further, and 32 keeps the aligned collector's batches small).
- Training (B = 32, UTD 1, batch 256, 256-256 MLPs, 2 torch threads): see the sanity-run numbers below; the
  SAC update (~2–3 ms) dominates, so wall ≈ steps × update time.

## The finding that shaped RS-1: a residual breaks an echo-matching base
`lead` (all `FilterController`s) registers its own command in its `DelayEstimator` and matches the blue echo of
later packets against that log for the send→apply delay.  The env sends `base + a·scale` instead, so with any
residual the echo never matches.  Measured at nominal (200, 50), base alone with a **constant** offset a = −0.1
(3.8 px): `n_unmatched` 0 → 1220 / 1230 packets, delay samples 1200 → 16, d̂ 0.73 → 14 ms, horizon 66 → 80 ms,
**Error 2.30 → 6.45 %**; Gaussian noise σ 0.3: 6.94 %.  So sanity runs 1–3 (below) were fighting a base that the
residual itself had broken, which is why every one of them was worse than the base.
Fix (`residual.sync_base_commands`, on by default, `env.sync_base`): wrap `env.command_from_action` on the instance
and overwrite the newest `delay.log` entry (+ `cmd_x/y` diagnostics) of each controller with the command actually
sent.  After the fix the same offsets cost: constant −0.1 → 2.33 %, σ 0.05 → 2.36 %, σ 0.3 → 3.23 % (`n_unmatched`
0, d̂ 0.74 ms).  The clean env-side change would be a `Controller.notify_sent(t, cmd)` hook in the protocol.
Bases without a delay estimator (`spline`, `hedge`) have nothing to sync (returns 0).

## Sanity runs (50k steps, nominal (200, 50), base = lead, B = 32, eval 32 paths seed 100000; base = 2.24 % / p95 4.13 / pass 9.4 %)
| run | settings | 20k | 30k | 40k | 50k | final (96 paths, seed 100001; base 1.99) | steps/s |
|---|---|---|---|---|---|---|---|
| sanity | scale 1.0, warm σ 0.1, lr_a 3e-4, UTD 1, no sync | 23.88 (|a| .46) | 7.65 | 5.17 | 8.53 | 11.16 | 119 (test suite running) / 210 |
| sanity2 | scale 1.0, warm σ 0.3, l2 .005, lr_a 1e-4, UTD 1, no sync | 2.91 (|a| .37) | 4.64 | 7.88 | 3.02 | 4.98 | 132 |
| sanity3 | + scale 0.5, UTD 0.5, no sync | 2.68 | 2.48 | 2.44 | 3.57 | 6.81 | 349 (alone ~405) |
| **sanity4** | sanity3 settings + `sync_base` (**the new defaults**) | **1.99** (|a| .15, p95 3.83, pass 21.9 %) | 2.03 | 1.98 | 2.15 | **1.95** (p95 3.60, pass 16.7 %) | 340 (alone ~400) |
Reading: run 1 is the critic-extrapolation jump (the warm-start data covered |a| ≲ 0.3, the zero-init output layer
moves ~lr per Adam step and UTD 1 × B = 32 actor updates per batched step → |a| 0.46 within one eval interval);
runs 2–3 fixed the jump but stayed above the base because the base's delay estimate was broken by the residual.
sanity4 is at or below the base at every eval after the warm-start (paired, same seed) and 1.95 vs 1.99 on the
final seed — "not worse than the base at 50k" holds; the margin is inside the 32/96-path noise, the 1M runs decide.
Caveats: the first path of every eval env starts at the pane corner (included, as in `reports/classical.md`); the
base here runs without the harness's in-flight guard (nominal (100, 10): 10.75 % vs 8.29 % in the report).

## Launched runs (2026-09-25 08:05 local, all in parallel, `nohup`, 2 torch threads each, 1M steps, `--wall-budget 19800`)
| run_id (runs/<id>/) | log | PID | cell | seed |
|---|---|---|---|---|
| residual_lead_nominal_s200z50_seed0_0f5420 | runs/residual_lead_nominal_200x50_seed0.log | 64059 | (200, 50) | 0 |
| residual_lead_nominal_s200z50_seed1_2f8fd1 | runs/residual_lead_nominal_200x50_seed1.log | 64060 | (200, 50) | 1 |
| residual_lead_nominal_s200z50_seed2_f802c1 | runs/residual_lead_nominal_200x50_seed2.log | 64061 | (200, 50) | 2 |
| residual_lead_nominal_s100z10_seed0_ab3d96 | runs/residual_lead_nominal_100x10_seed0.log | 64062 | (100, 10) | 0 |
| pure_nominal_s200z50_seed0_aca72e (A1 ablation) | runs/pure_nominal_200x50_seed0.log | 64063 | (200, 50) | 0 |
Bases on the eval seed: (200, 50) 2.24 % / p95 4.13 / pass 9.4 %; (100, 10) 10.75 % / p95 24.14 / pass 0 %.
Throughput with all five running: ~280 steps/s each during the warm-start (critic only), **~135 steps/s with full
updates (pure ~148)** → 1M steps ≈ 2.0–2.1 h, **expected finish ≈ 10:05–10:15 local** (total wall ≈ 2.2 h, within
the 6 h budget); the wall budget (5.5 h) is a hard cap that still runs the final eval and writes the registry row.
At 100k steps (two evals after the warm-start; base in brackets): residual (200, 50) seeds 0/1/2 = 2.05 / 1.81 / 2.21 %
(2.24), pass 16 / 22 / 12 % (9.4); residual (100, 10) = 9.69 % (10.75); pure (200, 50) = 2.86 % (base 2.24, |a| 0.33).  Evals every 25k steps (32 paths), final eval
96 paths on seed 100001, `best.pt` by periodic mean, `latest.pt` every 50k.
Git commit of the runs: `c26e52d` (registry column); env-only throughput at launch 3.9–4.0k steps/s (residual),
29k (pure: no Python controller per env).

## How to read progress
```
tail -n 5 runs/<run_id>/eval.csv        # step, time, profile, eval_mean, eval_p95, eval_pass, eval_paths, eval_abs_a
tail -n 3 runs/<run_id>/train.csv       # sps (steps/s incl. updates), train_err_mean (last 64 training paths), |a|, alpha, losses
grep -E "^\[(base|eval|final)" runs/<run_id>.log
tail -n 5 runs/registry.csv              # one row per finished run (status finished | wall_budget | failed)
uv run tensorboard --logdir runs        # eval/eval_mean, train/critic_loss, ...
```
`eval_abs_a` is the mean |a| of the deterministic policy: 0 during the warm-start (policy == base), then the size of
the learned correction in units of 2T.  A run is "at least the base" when `eval_mean` ≤ the `[base]` line (same seed).
