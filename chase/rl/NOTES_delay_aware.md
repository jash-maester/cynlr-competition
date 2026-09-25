# chase/rl — NOTES_delay_aware (DA-1 / DA-2, plans/05 A3 layers 1–3; DCAC / GRU out of scope)

## Layers, files, config keys
| Layer | What it adds | Where | Config |
|---|---|---|---|
| 1 DA-1a state augmentation | +6 obs features: `da_d_hat_ticks`, `da_d_sigma_ticks` (base's `DelayEstimator` d̂ / spread in UI ticks; **pure mode runs its own per-env estimator**, dither off, from the obs-builder packet/command hooks), `da_d_consistent`, `da_inflight`, `da_snap_age_ticks` = `((t_send − t_snap) + R̂ + T/2)/T`, `da_apply_offset_ticks` = `(snapshot age + d̂)/T` (expected apply tick offset). Command ages are **already in the base obs** (`cmd{j}_age`, M = 6, 100 ms units); `cmd_ages: true` repeats them in ticks. T = `tick_ms` (null → env `nominal_tick_ms` 5.5), R̂ = base `refresh_ms_hat` or obs `isi_ms` | `chase/rl/delay_aware.py` (`DelayFeatures`, `CombinedFeatures`, `build_features`); `residual.build_env` uses it | `env.delay_features: {enabled, tick_ms, cmd_ages, clip_ticks, prior_ms, prior_sigma_ms}` (null/absent = off → obs unchanged, 104) |
| 2 DA-1b credit alignment | no new code: `reward_mode: proxy` (ProxyCollector) + `train.n_step: n` (replay n-step per env stream, `rew = Σ γ^k r_{t+k}`, `disc = γ^n`, done 0). n ≥ d_max in steps: apply 1–2 slots after send + flags 1–2 packets later → **n = 3** default, 4 conservative. Aligned = existing `AlignedCollector` | `configs/sac_residual_nstep.yaml`; `nstep_targets()` hand-check | `env.reward_mode`, `train.n_step` |
| 3 DA-2 aux forecast head | shared encoder = actor trunk `actor.net[:-1]` (no networks/sac change); `AuxForecastHead` MLP → green displacement k ∈ {1,2,4,8} ticks after the newest snapshot, in `v_ref` units. Own Adam over head (+ trunk unless `detach`), Huber/MSE × `weight`, one aux step per SAC update (also in the critic warm-start: zero-init output layer keeps the policy at the base while the trunk learns). Targets = **twin ground truth** via `ForecastLabeler`: per-step ring of `(n_ticks_total, green_pos, path_id)` from `env.backend.twin`; obs labelled when the ring covers `env.snap_tick + 8` (1–2 steps: the snapshot is ~11 ticks stale); skipped ticks interpolated; junction-crossing horizons and the app's uninitialised (0,0) snapshot masked. Head state saved in `latest.pt/best.pt` `extra["aux"]` | `chase/rl/aux_head.py` (`AuxConfig`, `AuxTrainer`, `AuxBuffer`, `ForecastLabeler`); `ChaseTrainer(aux_cfg=)` hooks: `aux.observe` before `env.step`, `aux.update` after each SAC update, reset on env reset | `aux: {enabled, horizons, weight, lr, hidden, detach, loss, buffer_size, batch_size, aux_every, max_wait_steps, target_clip, ring}` |

Backward compatibility: `delay_features` / `aux` absent → identical behaviour and obs dim (residual tests unchanged, 203 + 6 green).
Costs (B = 32, M2, contended): delay block ~0.1 ms/step (bank read), labeller 0.67 ms/step (~3 % of the env), aux update ≈ one small MLP step.
Real-app note: layer 1 is client-side only; layer 3's labeller would be fed by future *observed* snapshots instead of the twin (delayed self-supervision).

## Tests (`tests/rl/test_delay_aware.py`, 6 tests)
obs dim 104 → 110 (+12 with `cmd_ages`), finite, `apply_offset == snap_age + d_hat`, bank d̂ matches; pure mode own estimator (sub-tick d̂, 0 unmatched, reset clears);
n-step returns via `ChaseTrainer` collector → `PenalisedBuffer` → replay hand-checked (`rew`, `disc`, `done`, `act`, L2 penalty); labeller vs independent twin truth
(exact-tick targets equal, mask > 80 %, |target| grows with k); aux head on synthetic data (loss < 20 % of start, actor output layer untouched, `detach` freezes the trunk,
masked loss 0, state round-trip); 2k-step loop with aux + delay features + proxy n = 3 (finite losses, evals, checkpoint carries `aux`).

## Checks run (2026-09-25, five 1M runs sharing the CPU, nice 15)
- `--dry-run` of `sac_delay_aware.yaml` (obs_dim 110, aux on) and `sac_residual_nstep.yaml` (n_step 3): both `status=finished`, export latency 0.03 ms.
- 20k-step check of `sac_delay_aware.yaml`, nominal (200, 50), base = lead, warm-up 5k, eval every 5k (32 paths, seed 100000), `runs/checks/da_check20k_*`
  (own registry `runs/checks/registry.csv`): periodic mean 2.24 (5k, = base, warm-up) → **1.96** (10k, |a| .17, pass 15.6 %) → 2.19 → 2.24 (20k, p95 4.81)
  vs base **2.24** / p95 4.13 / pass 9.4 %; final 96 paths seed 100001: **1.93 % / p95 3.85 / pass 20.8 %** vs base 1.99 / 3.55 / 17.7 % (paired).  Aux head:
  `aux_rmse_first` ≈ 0.04, `aux_rmse_last` ≈ 0.08 v_ref units (k = 1 / 8), loss finite throughout; 52 steps/s incl. updates with five 1M runs sharing the CPU.
  Same picture as the residual sanity4 run at 20k (1.99): within 32/96-path noise; nothing separates the layers before the 1M ablations.

## Ablation launch commands (later, NOT launched; 1 seed, 1M steps, ~2 h each at 2 threads when the CPU is free)
```
# residual + augmentation (layer 1)                       (200,50)                 and (100,10)
nohup uv run python scripts/train_sac.py --config configs/sac_delay_aware.yaml --set aux.enabled=false --tag residual_aug --seed 0 --steps 1000000 --wall-budget 19800 > runs/residual_aug_nominal_200x50_seed0.log 2>&1 &
nohup uv run python scripts/train_sac.py --config configs/sac_delay_aware.yaml --set aux.enabled=false --tag residual_aug --seed 0 --speed 100 --size 10 --steps 1000000 --wall-budget 19800 > runs/residual_aug_nominal_100x10_seed0.log 2>&1 &
# residual + augmentation + aux head (layers 1 + 3)
nohup uv run python scripts/train_sac.py --config configs/sac_delay_aware.yaml --tag residual_aug_aux --seed 0 --steps 1000000 --wall-budget 19800 > runs/residual_aug_aux_nominal_200x50_seed0.log 2>&1 &
nohup uv run python scripts/train_sac.py --config configs/sac_delay_aware.yaml --tag residual_aug_aux --seed 0 --speed 100 --size 10 --steps 1000000 --wall-budget 19800 > runs/residual_aug_aux_nominal_100x10_seed0.log 2>&1 &
# residual + n-step proxy (layer 2, vs the aligned sac_residual.yaml runs already in the registry)
nohup uv run python scripts/train_sac.py --config configs/sac_residual_nstep.yaml --seed 0 --steps 1000000 --wall-budget 19800 > runs/residual_nstep_nominal_200x50_seed0.log 2>&1 &
nohup uv run python scripts/train_sac.py --config configs/sac_residual_nstep.yaml --seed 0 --speed 100 --size 10 --steps 1000000 --wall-budget 19800 > runs/residual_nstep_nominal_100x10_seed0.log 2>&1 &
```
Compare `eval_mean` / `eval_pass` (final, 96 paths, seed 100001) against the same-seed `residual_lead_*` rows in `runs/registry.csv` (paired, common random numbers);
`train.csv` also logs `aux_loss`, `aux_rmse_first/last` (v_ref units) for the aux runs.  Robustness ablation afterwards: `--profile harsh` / `ood` on the best variant.
