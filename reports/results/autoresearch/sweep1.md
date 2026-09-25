# Evaluation `sweep1` (2026-09-25)

Methods: lead, jpf, oracle, sac:runs/residual_jpf_pmix_smix_seed0_5ddc9d, sac:runs/pure_nominal_s200z50_seed0_aca72e · profiles: s_none, s_tight, s_nominal, s_relaxed, s_heavy, s_extreme, f_jitter, f_rxslow, f_tickslow, f_loss, f_obsnoise, f_net, f_spikes, realistic · cells (speed, size): (200, 50), (300, 25), (100, 10) · 64 paths per cell · eval seed 100000 (+ cell index; common random numbers per cell) · command clock 5.5 ms · checkpoint `latest.pt` · 2576 s on 6 worker(s).

Metric: the app's Error % per path (flagged UI ticks / ticks, the twin's own counter); pass = Error % < 1 %; 95 % CI = percentile bootstrap over paths.  Classical names run through the classical grid evaluator (client-side in-flight guard, as `reports/classical.md`); `env:`, `oracle`, `sac:` and `base:` rows run inside `ChaseEnv` (one command per clock slot unless ChaseEnv's client-side in-flight guard (AckGuard, max_inflight 1, min_send 5 ms; the controller's own in-flight count when it has one) withholds it — `skip` = withheld slots); `base:` = the SAC run's base controller alone in that env (a = 0); SAC labels are `sac:<tag>@<train speed>x<train size>/seed<k>`.  Error budget columns as in `reports/classical.md`: `junction ±5` / `transient ±20` = share of flagged ticks near a path boundary; misses split into `timing` / `forecast` / `dither/clip`; `H` = forecast horizon, `d̂` / `d` = estimated / true send→apply delay (ms), `skip` = sends withheld by the guard.

## Headline

Profile **s_none**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 7.62 (3) | 4.54 (3) | 8.60 (2) | 20.22 (0) | 67.88 (0) | 0.00 (100) |
| 200 | 50 | **jpf** 0.43 (89) | 0.59 (78) | 0.72 (72) | 1.42 (27) | 40.27 (2) | 0.00 (100) |
| 300 | 25 | **jpf** 1.07 (59) | 0.50 (89) | 0.97 (64) | 2.11 (25) | 41.19 (5) | 0.00 (100) |

Profile **s_tight**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 8.39 (5) | 6.22 (3) | 8.78 (0) | 19.66 (0) | 68.00 (0) | 0.00 (100) |
| 200 | 50 | **jpf** 0.81 (72) | 0.61 (75) | 0.65 (75) | 1.38 (31) | 40.08 (3) | 0.00 (100) |
| 300 | 25 | **jpf** 1.13 (58) | 0.58 (83) | 0.65 (75) | 2.12 (23) | 41.21 (5) | 0.00 (100) |

Profile **s_nominal**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 9.05 (3) | 6.61 (2) | 10.20 (3) | 20.62 (0) | 67.78 (0) | 0.00 (100) |
| 200 | 50 | **jpf** 0.96 (61) | 1.19 (59) | 1.03 (59) | 1.40 (30) | 39.84 (3) | 0.00 (100) |
| 300 | 25 | **jpf** 1.22 (50) | 1.18 (47) | 0.82 (66) | 2.28 (17) | 41.20 (5) | 0.00 (100) |

Profile **s_relaxed**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 10.67 (2) | 8.18 (2) | 10.05 (0) | 20.51 (0) | 66.96 (0) | 0.00 (100) |
| 200 | 50 | **jpf** 2.35 (30) | 1.76 (41) | 2.56 (23) | 1.75 (22) | 39.56 (2) | 0.00 (100) |
| 300 | 25 | **jpf** 1.68 (34) | 1.96 (34) | 1.44 (50) | 2.43 (19) | 40.50 (5) | 0.00 (100) |

Profile **s_heavy**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **lead** 11.89 (0) | 11.06 (0) | 12.58 (0) | 21.06 (0) | 66.58 (0) | 0.00 (100) |
| 200 | 50 | **jpf** 2.63 (17) | 2.58 (25) | 2.83 (20) | 1.78 (25) | 38.82 (3) | 0.00 (100) |
| 300 | 25 | **jpf** 2.33 (19) | 2.95 (16) | 2.27 (30) | 2.84 (12) | 40.19 (5) | 0.00 (100) |

Profile **s_extreme**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **lead** 13.83 (0) | 15.83 (0) | 14.59 (0) | 23.99 (0) | 63.67 (0) | 0.00 (100) |
| 200 | 50 | **jpf** 5.46 (3) | 5.36 (6) | 5.14 (5) | 4.02 (11) | 37.05 (3) | 0.00 (100) |
| 300 | 25 | **lead** 5.10 (8) | 5.76 (3) | 5.23 (5) | 5.36 (9) | 38.03 (5) | 0.00 (100) |

Profile **f_jitter**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 10.42 (2) | 8.72 (2) | 10.93 (2) | 24.24 (0) | 67.95 (0) | 0.00 (100) |
| 200 | 50 | **jpf** 1.51 (39) | 1.35 (38) | 1.78 (30) | 2.14 (17) | 40.42 (3) | 0.00 (100) |
| 300 | 25 | **jpf** 1.02 (50) | 1.70 (31) | 1.03 (56) | 4.22 (9) | 41.27 (3) | 0.00 (100) |

Profile **f_rxslow**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 9.20 (3) | 6.97 (3) | 8.78 (3) | 35.40 (0) | 66.77 (0) | 0.00 (100) |
| 200 | 50 | **jpf** 1.17 (55) | 1.12 (48) | 0.95 (55) | 5.28 (16) | 37.05 (3) | 0.00 (100) |
| 300 | 25 | **jpf** 0.92 (62) | 0.93 (64) | 0.67 (75) | 13.43 (5) | 45.35 (6) | 0.00 (100) |

Profile **f_tickslow**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 1.66 (41) | 3.92 (9) | 1.85 (38) | 4.05 (16) | 42.39 (2) | 0.00 (100) |
| 200 | 50 | **jpf** 0.24 (94) | 0.38 (94) | 0.52 (81) | 0.70 (66) | 16.62 (22) | 0.00 (100) |
| 300 | 25 | **jpf** 0.22 (95) | 0.29 (97) | 0.18 (98) | 0.70 (72) | 16.28 (23) | 0.00 (100) |

Profile **f_loss**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 8.89 (2) | 6.51 (2) | 9.56 (5) | 22.98 (0) | 68.05 (0) | 0.00 (100) |
| 200 | 50 | **jpf** 1.08 (59) | 0.99 (59) | 0.91 (61) | 2.45 (8) | 40.15 (2) | 0.01 (100) |
| 300 | 25 | **jpf** 0.73 (73) | 0.77 (73) | 0.96 (64) | 4.10 (16) | 41.14 (5) | 0.01 (100) |

Profile **f_obsnoise**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 8.78 (3) | 8.54 (0) | 8.98 (3) | 49.14 (0) | 74.66 (0) | 0.00 (100) |
| 200 | 50 | **jpf** 1.25 (45) | 1.64 (42) | 1.70 (41) | 14.81 (2) | 51.25 (2) | 0.00 (100) |
| 300 | 25 | **lead** 4.48 (3) | 2.09 (16) | 1.37 (36) | 18.40 (0) | 50.75 (0) | 0.00 (100) |

Profile **f_net**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 19.57 (0) | 18.72 (0) | 18.62 (0) | 49.17 (0) | 72.30 (0) | 0.51 (75) |
| 200 | 50 | **jpf** 1.96 (22) | 2.83 (20) | 1.77 (34) | 10.82 (6) | 40.77 (3) | 0.01 (100) |
| 300 | 25 | **lead** 6.97 (0) | 9.09 (0) | 6.85 (0) | 28.39 (0) | 55.41 (0) | 0.61 (84) |

Profile **f_spikes**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 9.05 (3) | 5.53 (3) | 10.91 (2) | 21.04 (0) | 67.88 (0) | 0.00 (100) |
| 200 | 50 | **jpf** 0.96 (61) | 0.80 (69) | 1.02 (55) | 1.59 (27) | 40.09 (3) | 0.00 (100) |
| 300 | 25 | **jpf** 1.22 (50) | 1.06 (64) | 0.76 (70) | 2.57 (16) | 41.16 (5) | 0.01 (100) |

Profile **realistic**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **lead** 12.21 (0) | 10.64 (3) | 11.87 (0) | 31.60 (0) | 68.76 (0) | 0.00 (100) |
| 200 | 50 | **jpf** 2.24 (28) | 2.73 (12) | 2.66 (25) | 19.24 (0) | 54.43 (0) | 0.00 (100) |
| 300 | 25 | **jpf** 1.10 (52) | 1.07 (56) | 1.36 (47) | 2.70 (16) | 36.50 (5) | 0.00 (100) |


## Paired differences

Baseline: **jpf** (paired over path index; negative Δ mean / positive Δ pass = better).

| profile | speed | size | method | n | Δ mean % [95 % CI] | Δ pass % [95 % CI] | win % |
|---|---|---|---|---|---|---|---|
| s_none | 100 | 10 | lead | 64 | +1.92 [+1.31, +2.45] | -3 [-8, +0] | 11 |
| s_none | 100 | 10 | oracle | 64 | -7.62 [-9.24, -6.22] | +97 [+92, +100] | 100 |
| s_none | 100 | 10 | sac:residual_jpf@200x50/seed0 | 64 | -3.09 [-4.15, -2.11] | +0 [-6, +6] | 75 |
| s_none | 100 | 10 | base:residual_jpf@200x50/seed0 | 64 | +0.98 [+0.11, +1.86] | -2 [-5, +0] | 36 |
| s_none | 100 | 10 | sac:pure@200x50/seed0 | 64 | +12.60 [+9.82, +15.64] | -3 [-8, +0] | 3 |
| s_none | 100 | 10 | base:pure@200x50/seed0 | 64 | +60.26 [+56.82, +63.93] | -3 [-8, +0] | 0 |
| s_tight | 100 | 10 | lead | 64 | +1.03 [+0.42, +1.58] | -3 [-8, +0] | 23 |
| s_tight | 100 | 10 | oracle | 64 | -8.39 [-10.05, -6.87] | +95 [+89, +100] | 98 |
| s_tight | 100 | 10 | sac:residual_jpf@200x50/seed0 | 64 | -2.17 [-3.23, -1.13] | -2 [-8, +3] | 69 |
| s_tight | 100 | 10 | base:residual_jpf@200x50/seed0 | 64 | +0.39 [-0.36, +1.15] | -5 [-11, +0] | 39 |
| s_tight | 100 | 10 | sac:pure@200x50/seed0 | 64 | +11.27 [+8.67, +14.15] | -5 [-11, +0] | 6 |
| s_tight | 100 | 10 | base:pure@200x50/seed0 | 64 | +59.61 [+56.25, +63.29] | -5 [-11, +0] | 0 |
| s_nominal | 100 | 10 | lead | 64 | +0.39 [-0.41, +1.12] | -3 [-8, +0] | 30 |
| s_nominal | 100 | 10 | oracle | 64 | -9.05 [-10.78, -7.61] | +97 [+92, +100] | 100 |
| s_nominal | 100 | 10 | sac:residual_jpf@200x50/seed0 | 64 | -2.44 [-3.51, -1.36] | -2 [-5, +0] | 72 |
| s_nominal | 100 | 10 | base:residual_jpf@200x50/seed0 | 64 | +1.15 [+0.34, +2.01] | +0 [-6, +6] | 38 |
| s_nominal | 100 | 10 | sac:pure@200x50/seed0 | 64 | +11.57 [+8.74, +14.53] | -3 [-8, +0] | 11 |
| s_nominal | 100 | 10 | base:pure@200x50/seed0 | 64 | +58.73 [+55.37, +62.30] | -3 [-8, +0] | 0 |
| s_relaxed | 100 | 10 | lead | 64 | +0.07 [-0.61, +0.77] | -2 [-5, +0] | 38 |
| s_relaxed | 100 | 10 | oracle | 64 | -10.67 [-12.78, -8.83] | +98 [+95, +100] | 100 |
| s_relaxed | 100 | 10 | sac:residual_jpf@200x50/seed0 | 64 | -2.49 [-4.15, -0.89] | +0 [-5, +5] | 59 |
| s_relaxed | 100 | 10 | base:residual_jpf@200x50/seed0 | 64 | -0.62 [-1.96, +0.75] | -2 [-5, +0] | 53 |
| s_relaxed | 100 | 10 | sac:pure@200x50/seed0 | 64 | +9.84 [+7.62, +12.22] | -2 [-5, +0] | 11 |
| s_relaxed | 100 | 10 | base:pure@200x50/seed0 | 64 | +56.29 [+52.98, +59.60] | -2 [-5, +0] | 0 |
| s_heavy | 100 | 10 | lead | 64 | -0.44 [-1.33, +0.37] | +0 [+0, +0] | 52 |
| s_heavy | 100 | 10 | oracle | 64 | -12.33 [-14.10, -10.73] | +100 [+100, +100] | 100 |
| s_heavy | 100 | 10 | sac:residual_jpf@200x50/seed0 | 64 | -1.27 [-2.98, +0.48] | +0 [+0, +0] | 58 |
| s_heavy | 100 | 10 | base:residual_jpf@200x50/seed0 | 64 | +0.25 [-1.11, +1.62] | +0 [+0, +0] | 47 |
| s_heavy | 100 | 10 | sac:pure@200x50/seed0 | 64 | +8.73 [+6.13, +11.81] | +0 [+0, +0] | 25 |
| s_heavy | 100 | 10 | base:pure@200x50/seed0 | 64 | +54.25 [+51.04, +57.71] | +0 [+0, +0] | 0 |
| s_extreme | 100 | 10 | lead | 64 | -0.18 [-0.80, +0.42] | +0 [+0, +0] | 33 |
| s_extreme | 100 | 10 | oracle | 64 | -14.01 [-15.73, -12.43] | +100 [+100, +100] | 100 |
| s_extreme | 100 | 10 | sac:residual_jpf@200x50/seed0 | 64 | +1.82 [+0.20, +3.50] | +0 [+0, +0] | 39 |
| s_extreme | 100 | 10 | base:residual_jpf@200x50/seed0 | 64 | +0.58 [-1.03, +2.18] | +0 [+0, +0] | 52 |
| s_extreme | 100 | 10 | sac:pure@200x50/seed0 | 64 | +9.98 [+7.26, +12.95] | +0 [+0, +0] | 22 |
| s_extreme | 100 | 10 | base:pure@200x50/seed0 | 64 | +49.66 [+46.55, +53.04] | +0 [+0, +0] | 0 |
| f_jitter | 100 | 10 | lead | 64 | +0.40 [-0.59, +1.24] | -2 [-5, +0] | 31 |
| f_jitter | 100 | 10 | oracle | 64 | -10.42 [-12.44, -8.68] | +98 [+95, +100] | 100 |
| f_jitter | 100 | 10 | sac:residual_jpf@200x50/seed0 | 64 | -1.70 [-3.20, -0.27] | +0 [-5, +5] | 56 |
| f_jitter | 100 | 10 | base:residual_jpf@200x50/seed0 | 64 | +0.51 [-0.58, +1.62] | +0 [-5, +5] | 28 |
| f_jitter | 100 | 10 | sac:pure@200x50/seed0 | 64 | +13.82 [+11.36, +16.47] | -2 [-5, +0] | 3 |
| f_jitter | 100 | 10 | base:pure@200x50/seed0 | 64 | +57.53 [+54.49, +60.64] | -2 [-5, +0] | 0 |
| f_rxslow | 100 | 10 | lead | 64 | +0.76 [-0.34, +1.71] | -2 [-6, +3] | 36 |
| f_rxslow | 100 | 10 | oracle | 64 | -9.20 [-11.12, -7.43] | +97 [+92, +100] | 98 |
| f_rxslow | 100 | 10 | sac:residual_jpf@200x50/seed0 | 64 | -2.22 [-3.53, -0.98] | +0 [-6, +6] | 59 |
| f_rxslow | 100 | 10 | base:residual_jpf@200x50/seed0 | 64 | -0.41 [-1.23, +0.38] | +0 [-5, +5] | 47 |
| f_rxslow | 100 | 10 | sac:pure@200x50/seed0 | 64 | +26.21 [+23.69, +28.89] | -3 [-8, +0] | 0 |
| f_rxslow | 100 | 10 | base:pure@200x50/seed0 | 64 | +57.58 [+53.58, +61.44] | -3 [-8, +0] | 0 |
| f_tickslow | 100 | 10 | lead | 64 | +1.22 [+0.80, +1.61] | -27 [-42, -11] | 22 |
| f_tickslow | 100 | 10 | oracle | 64 | -1.66 [-2.10, -1.28] | +59 [+48, +72] | 80 |
| f_tickslow | 100 | 10 | sac:residual_jpf@200x50/seed0 | 64 | +2.26 [+1.56, +2.95] | -31 [-45, -17] | 17 |
| f_tickslow | 100 | 10 | base:residual_jpf@200x50/seed0 | 64 | +0.19 [-0.26, +0.60] | -3 [-17, +9] | 30 |
| f_tickslow | 100 | 10 | sac:pure@200x50/seed0 | 64 | +2.39 [+1.50, +3.35] | -25 [-41, -9] | 22 |
| f_tickslow | 100 | 10 | base:pure@200x50/seed0 | 64 | +40.72 [+36.45, +45.26] | -39 [-52, -27] | 2 |
| f_loss | 100 | 10 | lead | 64 | +0.71 [-0.07, +1.50] | +2 [-3, +8] | 36 |
| f_loss | 100 | 10 | oracle | 64 | -8.89 [-10.60, -7.43] | +98 [+95, +100] | 100 |
| f_loss | 100 | 10 | sac:residual_jpf@200x50/seed0 | 64 | -2.39 [-3.68, -1.17] | +0 [-5, +5] | 70 |
| f_loss | 100 | 10 | base:residual_jpf@200x50/seed0 | 64 | +0.67 [-0.32, +1.71] | +3 [-3, +9] | 42 |
| f_loss | 100 | 10 | sac:pure@200x50/seed0 | 64 | +14.09 [+11.51, +16.90] | -2 [-5, +0] | 3 |
| f_loss | 100 | 10 | base:pure@200x50/seed0 | 64 | +59.15 [+55.61, +62.74] | -2 [-5, +0] | 0 |
| f_obsnoise | 100 | 10 | lead | 64 | +1.43 [+0.79, +2.04] | -3 [-8, +0] | 20 |
| f_obsnoise | 100 | 10 | oracle | 64 | -8.78 [-10.37, -7.25] | +97 [+92, +100] | 98 |
| f_obsnoise | 100 | 10 | sac:residual_jpf@200x50/seed0 | 64 | -0.24 [-1.47, +0.97] | -3 [-8, +0] | 47 |
| f_obsnoise | 100 | 10 | base:residual_jpf@200x50/seed0 | 64 | +0.20 [-0.65, +1.10] | +0 [-5, +5] | 45 |
| f_obsnoise | 100 | 10 | sac:pure@200x50/seed0 | 64 | +40.36 [+37.22, +43.46] | -3 [-8, +0] | 0 |
| f_obsnoise | 100 | 10 | base:pure@200x50/seed0 | 64 | +65.88 [+62.77, +69.17] | -3 [-8, +0] | 0 |
| f_net | 100 | 10 | lead | 64 | +0.83 [-0.47, +2.05] | +0 [+0, +0] | 44 |
| f_net | 100 | 10 | oracle | 64 | -19.06 [-21.88, -16.61] | +75 [+64, +86] | 100 |
| f_net | 100 | 10 | sac:residual_jpf@200x50/seed0 | 64 | -0.85 [-2.41, +0.66] | +0 [+0, +0] | 52 |
| f_net | 100 | 10 | base:residual_jpf@200x50/seed0 | 64 | -0.95 [-2.30, +0.49] | +0 [+0, +0] | 56 |
| f_net | 100 | 10 | sac:pure@200x50/seed0 | 64 | +29.60 [+27.03, +32.18] | +0 [+0, +0] | 0 |
| f_net | 100 | 10 | base:pure@200x50/seed0 | 64 | +52.73 [+49.07, +56.21] | +0 [+0, +0] | 0 |
| f_spikes | 100 | 10 | lead | 64 | +0.39 [-0.41, +1.12] | -3 [-8, +0] | 30 |
| f_spikes | 100 | 10 | oracle | 64 | -9.05 [-10.78, -7.61] | +97 [+92, +100] | 100 |
| f_spikes | 100 | 10 | sac:residual_jpf@200x50/seed0 | 64 | -3.52 [-4.68, -2.42] | +0 [-5, +5] | 77 |
| f_spikes | 100 | 10 | base:residual_jpf@200x50/seed0 | 64 | +1.86 [+0.27, +3.47] | -2 [-8, +3] | 38 |
| f_spikes | 100 | 10 | sac:pure@200x50/seed0 | 64 | +11.99 [+9.53, +14.78] | -3 [-8, +0] | 6 |
| f_spikes | 100 | 10 | base:pure@200x50/seed0 | 64 | +58.83 [+55.43, +62.31] | -3 [-8, +0] | 0 |
| realistic | 100 | 10 | lead | 64 | -0.19 [-1.15, +0.80] | -2 [-5, +0] | 48 |
| realistic | 100 | 10 | oracle | 64 | -12.41 [-14.74, -10.30] | +98 [+95, +100] | 100 |
| realistic | 100 | 10 | sac:residual_jpf@200x50/seed0 | 64 | -1.77 [-3.50, -0.17] | +2 [+0, +5] | 55 |
| realistic | 100 | 10 | base:residual_jpf@200x50/seed0 | 64 | -0.54 [-1.43, +0.36] | -2 [-5, +0] | 48 |
| realistic | 100 | 10 | sac:pure@200x50/seed0 | 64 | +19.19 [+16.57, +21.91] | -2 [-5, +0] | 2 |
| realistic | 100 | 10 | base:pure@200x50/seed0 | 64 | +56.35 [+52.85, +59.85] | -2 [-5, +0] | 0 |
| s_none | 200 | 50 | lead | 64 | +1.22 [+0.97, +1.46] | -61 [-73, -48] | 8 |
| s_none | 200 | 50 | oracle | 64 | -0.43 [-0.54, -0.32] | +11 [+5, +19] | 67 |
| s_none | 200 | 50 | sac:residual_jpf@200x50/seed0 | 64 | +0.16 [+0.05, +0.27] | -11 [-23, +2] | 19 |
| s_none | 200 | 50 | base:residual_jpf@200x50/seed0 | 64 | +0.29 [+0.12, +0.47] | -17 [-30, -6] | 23 |
| s_none | 200 | 50 | sac:pure@200x50/seed0 | 64 | +0.99 [+0.82, +1.16] | -62 [-75, -52] | 5 |
| s_none | 200 | 50 | base:pure@200x50/seed0 | 64 | +39.84 [+35.23, +44.29] | -88 [-95, -80] | 0 |
| s_tight | 200 | 50 | lead | 64 | +0.95 [+0.61, +1.29] | -48 [-62, -33] | 19 |
| s_tight | 200 | 50 | oracle | 64 | -0.81 [-1.02, -0.61] | +28 [+17, +39] | 88 |
| s_tight | 200 | 50 | sac:residual_jpf@200x50/seed0 | 64 | -0.20 [-0.43, +0.01] | +3 [-9, +16] | 41 |
| s_tight | 200 | 50 | base:residual_jpf@200x50/seed0 | 64 | -0.16 [-0.41, +0.07] | +3 [-11, +17] | 42 |
| s_tight | 200 | 50 | sac:pure@200x50/seed0 | 64 | +0.57 [+0.32, +0.82] | -41 [-55, -27] | 22 |
| s_tight | 200 | 50 | base:pure@200x50/seed0 | 64 | +39.27 [+34.69, +43.72] | -69 [-80, -56] | 0 |
| s_nominal | 200 | 50 | lead | 64 | +0.89 [+0.66, +1.12] | -36 [-50, -22] | 19 |
| s_nominal | 200 | 50 | oracle | 64 | -0.96 [-1.23, -0.72] | +39 [+28, +50] | 83 |
| s_nominal | 200 | 50 | sac:residual_jpf@200x50/seed0 | 64 | +0.22 [-0.14, +0.60] | -2 [-17, +14] | 39 |
| s_nominal | 200 | 50 | base:residual_jpf@200x50/seed0 | 64 | +0.07 [-0.29, +0.41] | -2 [-16, +14] | 47 |
| s_nominal | 200 | 50 | sac:pure@200x50/seed0 | 64 | +0.44 [+0.13, +0.74] | -31 [-45, -16] | 27 |
| s_nominal | 200 | 50 | base:pure@200x50/seed0 | 64 | +38.88 [+34.34, +43.24] | -58 [-70, -47] | 2 |
| s_relaxed | 200 | 50 | lead | 64 | +0.19 [-0.19, +0.56] | -14 [-25, -3] | 36 |
| s_relaxed | 200 | 50 | oracle | 64 | -2.35 [-2.92, -1.83] | +70 [+59, +81] | 92 |
| s_relaxed | 200 | 50 | sac:residual_jpf@200x50/seed0 | 64 | -0.59 [-1.26, -0.02] | +11 [-6, +27] | 50 |
| s_relaxed | 200 | 50 | base:residual_jpf@200x50/seed0 | 64 | +0.21 [-0.41, +0.79] | -6 [-20, +8] | 38 |
| s_relaxed | 200 | 50 | sac:pure@200x50/seed0 | 64 | -0.60 [-1.15, -0.05] | -8 [-20, +5] | 48 |
| s_relaxed | 200 | 50 | base:pure@200x50/seed0 | 64 | +37.21 [+32.92, +41.34] | -28 [-39, -17] | 0 |
| s_heavy | 200 | 50 | lead | 64 | +0.02 [-0.46, +0.39] | -5 [-11, +0] | 19 |
| s_heavy | 200 | 50 | oracle | 64 | -2.63 [-3.17, -2.13] | +83 [+73, +92] | 94 |
| s_heavy | 200 | 50 | sac:residual_jpf@200x50/seed0 | 64 | -0.05 [-0.70, +0.56] | +8 [-3, +20] | 55 |
| s_heavy | 200 | 50 | base:residual_jpf@200x50/seed0 | 64 | +0.20 [-0.54, +0.88] | +3 [-9, +16] | 45 |
| s_heavy | 200 | 50 | sac:pure@200x50/seed0 | 64 | -0.84 [-1.43, -0.33] | +8 [-3, +20] | 53 |
| s_heavy | 200 | 50 | base:pure@200x50/seed0 | 64 | +36.19 [+31.70, +40.56] | -14 [-25, -3] | 3 |
| s_extreme | 200 | 50 | lead | 64 | +0.02 [-0.22, +0.25] | -2 [-5, +0] | 27 |
| s_extreme | 200 | 50 | oracle | 64 | -5.46 [-6.29, -4.66] | +97 [+92, +100] | 100 |
| s_extreme | 200 | 50 | sac:residual_jpf@200x50/seed0 | 64 | -0.10 [-0.90, +0.68] | +3 [-2, +9] | 53 |
| s_extreme | 200 | 50 | base:residual_jpf@200x50/seed0 | 64 | -0.32 [-1.10, +0.39] | +2 [-5, +8] | 50 |
| s_extreme | 200 | 50 | sac:pure@200x50/seed0 | 64 | -1.44 [-2.07, -0.75] | +8 [+0, +16] | 73 |
| s_extreme | 200 | 50 | base:pure@200x50/seed0 | 64 | +31.58 [+27.51, +35.44] | +0 [-5, +5] | 3 |
| f_jitter | 200 | 50 | lead | 64 | +0.57 [+0.19, +0.91] | -28 [-42, -16] | 27 |
| f_jitter | 200 | 50 | oracle | 64 | -1.51 [-1.86, -1.20] | +61 [+50, +73] | 95 |
| f_jitter | 200 | 50 | sac:residual_jpf@200x50/seed0 | 64 | -0.16 [-0.57, +0.23] | -2 [-19, +16] | 48 |
| f_jitter | 200 | 50 | base:residual_jpf@200x50/seed0 | 64 | +0.27 [-0.18, +0.68] | -9 [-23, +6] | 42 |
| f_jitter | 200 | 50 | sac:pure@200x50/seed0 | 64 | +0.63 [+0.21, +1.07] | -22 [-36, -9] | 30 |
| f_jitter | 200 | 50 | base:pure@200x50/seed0 | 64 | +38.91 [+34.30, +43.35] | -36 [-47, -25] | 2 |
| f_rxslow | 200 | 50 | lead | 64 | +0.85 [+0.51, +1.17] | -36 [-50, -22] | 19 |
| f_rxslow | 200 | 50 | oracle | 64 | -1.17 [-1.54, -0.85] | +45 [+33, +58] | 75 |
| f_rxslow | 200 | 50 | sac:residual_jpf@200x50/seed0 | 64 | -0.05 [-0.39, +0.25] | -6 [-20, +8] | 38 |
| f_rxslow | 200 | 50 | base:residual_jpf@200x50/seed0 | 64 | -0.22 [-0.55, +0.10] | +0 [-14, +13] | 44 |
| f_rxslow | 200 | 50 | sac:pure@200x50/seed0 | 64 | +4.11 [+3.03, +5.28] | -39 [-52, -27] | 11 |
| f_rxslow | 200 | 50 | base:pure@200x50/seed0 | 64 | +35.88 [+31.15, +40.75] | -52 [-64, -39] | 2 |
| f_tickslow | 200 | 50 | lead | 64 | +0.66 [+0.49, +0.83] | -31 [-44, -19] | 9 |
| f_tickslow | 200 | 50 | oracle | 64 | -0.24 [-0.36, -0.14] | +6 [+2, +12] | 47 |
| f_tickslow | 200 | 50 | sac:residual_jpf@200x50/seed0 | 64 | +0.14 [+0.02, +0.26] | +0 [-8, +8] | 12 |
| f_tickslow | 200 | 50 | base:residual_jpf@200x50/seed0 | 64 | +0.28 [+0.08, +0.48] | -12 [-23, -2] | 14 |
| f_tickslow | 200 | 50 | sac:pure@200x50/seed0 | 64 | +0.46 [+0.31, +0.62] | -28 [-41, -16] | 14 |
| f_tickslow | 200 | 50 | base:pure@200x50/seed0 | 64 | +16.38 [+12.75, +20.21] | -72 [-83, -61] | 0 |
| f_loss | 200 | 50 | lead | 64 | +0.91 [+0.67, +1.14] | -38 [-50, -25] | 16 |
| f_loss | 200 | 50 | oracle | 64 | -1.08 [-1.35, -0.82] | +41 [+28, +53] | 88 |
| f_loss | 200 | 50 | sac:residual_jpf@200x50/seed0 | 64 | -0.09 [-0.42, +0.24] | +0 [-16, +16] | 44 |
| f_loss | 200 | 50 | base:residual_jpf@200x50/seed0 | 64 | -0.17 [-0.49, +0.17] | +2 [-12, +16] | 50 |
| f_loss | 200 | 50 | sac:pure@200x50/seed0 | 64 | +1.37 [+0.95, +1.78] | -52 [-64, -41] | 14 |
| f_loss | 200 | 50 | base:pure@200x50/seed0 | 64 | +39.07 [+34.53, +43.53] | -58 [-70, -45] | 0 |
| f_obsnoise | 200 | 50 | lead | 64 | +1.09 [+0.79, +1.41] | -39 [-52, -27] | 17 |
| f_obsnoise | 200 | 50 | oracle | 64 | -1.25 [-1.52, -0.97] | +55 [+42, +67] | 89 |
| f_obsnoise | 200 | 50 | sac:residual_jpf@200x50/seed0 | 64 | +0.39 [+0.09, +0.71] | -3 [-19, +12] | 33 |
| f_obsnoise | 200 | 50 | base:residual_jpf@200x50/seed0 | 64 | +0.46 [+0.13, +0.81] | -5 [-19, +9] | 36 |
| f_obsnoise | 200 | 50 | sac:pure@200x50/seed0 | 64 | +13.56 [+11.66, +15.36] | -44 [-58, -31] | 2 |
| f_obsnoise | 200 | 50 | base:pure@200x50/seed0 | 64 | +50.01 [+45.32, +54.46] | -44 [-56, -31] | 0 |
| f_net | 200 | 50 | lead | 64 | +0.89 [+0.51, +1.27] | -11 [-22, +0] | 28 |
| f_net | 200 | 50 | oracle | 64 | -1.95 [-2.28, -1.64] | +78 [+69, +88] | 91 |
| f_net | 200 | 50 | sac:residual_jpf@200x50/seed0 | 64 | +0.87 [+0.39, +1.38] | -2 [-14, +12] | 30 |
| f_net | 200 | 50 | base:residual_jpf@200x50/seed0 | 64 | -0.19 [-0.57, +0.16] | +12 [-2, +27] | 48 |
| f_net | 200 | 50 | sac:pure@200x50/seed0 | 64 | +8.86 [+7.00, +10.76] | -16 [-27, -5] | 5 |
| f_net | 200 | 50 | base:pure@200x50/seed0 | 64 | +38.81 [+34.26, +43.52] | -19 [-28, -9] | 0 |
| f_spikes | 200 | 50 | lead | 64 | +0.89 [+0.66, +1.12] | -36 [-50, -22] | 19 |
| f_spikes | 200 | 50 | oracle | 64 | -0.96 [-1.23, -0.72] | +39 [+28, +50] | 83 |
| f_spikes | 200 | 50 | sac:residual_jpf@200x50/seed0 | 64 | -0.16 [-0.47, +0.14] | +8 [-8, +23] | 42 |
| f_spikes | 200 | 50 | base:residual_jpf@200x50/seed0 | 64 | +0.06 [-0.26, +0.38] | -6 [-20, +6] | 45 |
| f_spikes | 200 | 50 | sac:pure@200x50/seed0 | 64 | +0.62 [+0.32, +0.92] | -34 [-50, -19] | 27 |
| f_spikes | 200 | 50 | base:pure@200x50/seed0 | 64 | +39.13 [+34.66, +43.48] | -58 [-70, -47] | 0 |
| realistic | 200 | 50 | lead | 64 | +1.02 [+0.51, +1.53] | -20 [-31, -9] | 28 |
| realistic | 200 | 50 | oracle | 64 | -2.24 [-2.73, -1.81] | +72 [+61, +83] | 91 |
| realistic | 200 | 50 | sac:residual_jpf@200x50/seed0 | 64 | +0.49 [-0.09, +1.08] | -16 [-25, -6] | 34 |
| realistic | 200 | 50 | base:residual_jpf@200x50/seed0 | 64 | +0.42 [-0.18, +1.02] | -3 [-16, +9] | 41 |
| realistic | 200 | 50 | sac:pure@200x50/seed0 | 64 | +17.00 [+14.89, +19.13] | -28 [-39, -17] | 2 |
| realistic | 200 | 50 | base:pure@200x50/seed0 | 64 | +52.19 [+48.07, +56.41] | -28 [-39, -17] | 0 |
| s_none | 300 | 25 | lead | 64 | +0.31 [-0.06, +0.62] | -28 [-39, -16] | 23 |
| s_none | 300 | 25 | oracle | 64 | -1.07 [-1.45, -0.76] | +41 [+30, +53] | 84 |
| s_none | 300 | 25 | sac:residual_jpf@200x50/seed0 | 64 | -0.57 [-0.95, -0.25] | +30 [+17, +44] | 50 |
| s_none | 300 | 25 | base:residual_jpf@200x50/seed0 | 64 | -0.10 [-0.39, +0.16] | +5 [-5, +14] | 42 |
| s_none | 300 | 25 | sac:pure@200x50/seed0 | 64 | +1.04 [+0.53, +1.60] | -34 [-48, -19] | 28 |
| s_none | 300 | 25 | base:pure@200x50/seed0 | 64 | +40.12 [+34.51, +45.77] | -55 [-66, -42] | 0 |
| s_tight | 300 | 25 | lead | 64 | +0.18 [-0.14, +0.45] | -25 [-38, -12] | 23 |
| s_tight | 300 | 25 | oracle | 64 | -1.12 [-1.44, -0.83] | +42 [+30, +55] | 88 |
| s_tight | 300 | 25 | sac:residual_jpf@200x50/seed0 | 64 | -0.54 [-0.86, -0.24] | +25 [+12, +38] | 55 |
| s_tight | 300 | 25 | base:residual_jpf@200x50/seed0 | 64 | -0.47 [-0.76, -0.20] | +17 [+5, +30] | 55 |
| s_tight | 300 | 25 | sac:pure@200x50/seed0 | 64 | +0.99 [+0.55, +1.46] | -34 [-47, -22] | 22 |
| s_tight | 300 | 25 | base:pure@200x50/seed0 | 64 | +40.08 [+34.46, +45.73] | -53 [-66, -41] | 0 |
| s_nominal | 300 | 25 | lead | 64 | +0.22 [-0.09, +0.48] | -20 [-34, -6] | 28 |
| s_nominal | 300 | 25 | oracle | 64 | -1.22 [-1.52, -0.94] | +50 [+38, +62] | 86 |
| s_nominal | 300 | 25 | sac:residual_jpf@200x50/seed0 | 64 | -0.04 [-0.24, +0.18] | -3 [-16, +9] | 45 |
| s_nominal | 300 | 25 | base:residual_jpf@200x50/seed0 | 64 | -0.39 [-0.74, -0.08] | +16 [+0, +31] | 58 |
| s_nominal | 300 | 25 | sac:pure@200x50/seed0 | 64 | +1.06 [+0.57, +1.59] | -33 [-47, -19] | 25 |
| s_nominal | 300 | 25 | base:pure@200x50/seed0 | 64 | +39.98 [+34.39, +45.69] | -45 [-58, -34] | 0 |
| s_relaxed | 300 | 25 | lead | 64 | +0.45 [+0.20, +0.67] | -20 [-31, -9] | 23 |
| s_relaxed | 300 | 25 | oracle | 64 | -1.67 [-2.00, -1.37] | +66 [+55, +77] | 95 |
| s_relaxed | 300 | 25 | sac:residual_jpf@200x50/seed0 | 64 | +0.29 [-0.15, +0.71] | +0 [-16, +16] | 34 |
| s_relaxed | 300 | 25 | base:residual_jpf@200x50/seed0 | 64 | -0.24 [-0.67, +0.13] | +16 [+2, +31] | 56 |
| s_relaxed | 300 | 25 | sac:pure@200x50/seed0 | 64 | +0.75 [+0.20, +1.30] | -16 [-28, -3] | 31 |
| s_relaxed | 300 | 25 | base:pure@200x50/seed0 | 64 | +38.83 [+33.34, +44.29] | -30 [-41, -17] | 3 |
| s_heavy | 300 | 25 | lead | 64 | +0.10 [-0.17, +0.34] | -8 [-16, +0] | 23 |
| s_heavy | 300 | 25 | oracle | 64 | -2.33 [-2.75, -1.94] | +81 [+72, +91] | 97 |
| s_heavy | 300 | 25 | sac:residual_jpf@200x50/seed0 | 64 | +0.62 [+0.19, +1.08] | -3 [-12, +6] | 39 |
| s_heavy | 300 | 25 | base:residual_jpf@200x50/seed0 | 64 | -0.06 [-0.49, +0.39] | +11 [+0, +23] | 55 |
| s_heavy | 300 | 25 | sac:pure@200x50/seed0 | 64 | +0.51 [-0.06, +1.13] | -6 [-16, +3] | 44 |
| s_heavy | 300 | 25 | base:pure@200x50/seed0 | 64 | +37.86 [+32.49, +43.18] | -14 [-23, -5] | 3 |
| s_extreme | 300 | 25 | lead | 64 | -0.08 [-0.31, +0.13] | +0 [+0, +0] | 23 |
| s_extreme | 300 | 25 | oracle | 64 | -5.18 [-6.03, -4.36] | +92 [+86, +98] | 98 |
| s_extreme | 300 | 25 | sac:residual_jpf@200x50/seed0 | 64 | +0.58 [-0.29, +1.45] | -5 [-11, +0] | 41 |
| s_extreme | 300 | 25 | base:residual_jpf@200x50/seed0 | 64 | +0.05 [-0.74, +0.79] | -3 [-8, +0] | 48 |
| s_extreme | 300 | 25 | sac:pure@200x50/seed0 | 64 | +0.18 [-0.69, +1.02] | +2 [-5, +8] | 52 |
| s_extreme | 300 | 25 | base:pure@200x50/seed0 | 64 | +32.85 [+28.11, +37.43] | -3 [-9, +3] | 6 |
| f_jitter | 300 | 25 | lead | 64 | +0.58 [+0.38, +0.77] | -27 [-38, -16] | 19 |
| f_jitter | 300 | 25 | oracle | 64 | -1.02 [-1.25, -0.80] | +50 [+38, +61] | 89 |
| f_jitter | 300 | 25 | sac:residual_jpf@200x50/seed0 | 64 | +0.67 [+0.35, +1.05] | -19 [-33, -6] | 23 |
| f_jitter | 300 | 25 | base:residual_jpf@200x50/seed0 | 64 | +0.00 [-0.23, +0.27] | +6 [-6, +19] | 47 |
| f_jitter | 300 | 25 | sac:pure@200x50/seed0 | 64 | +3.20 [+2.34, +4.19] | -41 [-55, -27] | 9 |
| f_jitter | 300 | 25 | base:pure@200x50/seed0 | 64 | +40.25 [+34.76, +45.69] | -47 [-59, -34] | 2 |
| f_rxslow | 300 | 25 | lead | 64 | +0.75 [+0.49, +0.99] | -47 [-59, -34] | 17 |
| f_rxslow | 300 | 25 | oracle | 64 | -0.92 [-1.16, -0.72] | +38 [+27, +50] | 89 |
| f_rxslow | 300 | 25 | sac:residual_jpf@200x50/seed0 | 64 | +0.00 [-0.25, +0.24] | +2 [-12, +16] | 44 |
| f_rxslow | 300 | 25 | base:residual_jpf@200x50/seed0 | 64 | -0.25 [-0.51, +0.00] | +12 [-2, +27] | 48 |
| f_rxslow | 300 | 25 | sac:pure@200x50/seed0 | 64 | +12.50 [+9.91, +15.16] | -58 [-70, -45] | 5 |
| f_rxslow | 300 | 25 | base:pure@200x50/seed0 | 64 | +44.43 [+39.03, +49.95] | -56 [-69, -44] | 0 |
| f_tickslow | 300 | 25 | lead | 64 | +0.45 [+0.34, +0.57] | -31 [-42, -20] | 11 |
| f_tickslow | 300 | 25 | oracle | 64 | -0.22 [-0.30, -0.15] | +5 [+0, +11] | 50 |
| f_tickslow | 300 | 25 | sac:residual_jpf@200x50/seed0 | 64 | +0.07 [-0.02, +0.15] | +2 [-5, +9] | 22 |
| f_tickslow | 300 | 25 | base:residual_jpf@200x50/seed0 | 64 | -0.04 [-0.11, +0.03] | +3 [-3, +9] | 30 |
| f_tickslow | 300 | 25 | sac:pure@200x50/seed0 | 64 | +0.48 [+0.34, +0.64] | -23 [-34, -12] | 9 |
| f_tickslow | 300 | 25 | base:pure@200x50/seed0 | 64 | +16.06 [+12.42, +19.72] | -72 [-83, -59] | 3 |
| f_loss | 300 | 25 | lead | 64 | +0.76 [+0.58, +0.93] | -45 [-59, -31] | 14 |
| f_loss | 300 | 25 | oracle | 64 | -0.72 [-0.91, -0.55] | +27 [+16, +38] | 86 |
| f_loss | 300 | 25 | sac:residual_jpf@200x50/seed0 | 64 | +0.04 [-0.12, +0.20] | +0 [-14, +12] | 41 |
| f_loss | 300 | 25 | base:residual_jpf@200x50/seed0 | 64 | +0.23 [-0.00, +0.47] | -9 [-23, +5] | 38 |
| f_loss | 300 | 25 | sac:pure@200x50/seed0 | 64 | +3.38 [+2.57, +4.22] | -58 [-70, -45] | 6 |
| f_loss | 300 | 25 | base:pure@200x50/seed0 | 64 | +40.41 [+34.83, +46.00] | -69 [-80, -56] | 0 |
| f_obsnoise | 300 | 25 | lead | 64 | -0.58 [-1.07, -0.14] | +0 [-6, +6] | 45 |
| f_obsnoise | 300 | 25 | oracle | 64 | -5.06 [-5.69, -4.44] | +97 [+92, +100] | 100 |
| f_obsnoise | 300 | 25 | sac:residual_jpf@200x50/seed0 | 64 | -2.97 [-3.55, -2.38] | +12 [+5, +20] | 92 |
| f_obsnoise | 300 | 25 | base:residual_jpf@200x50/seed0 | 64 | -3.69 [-4.25, -3.13] | +33 [+22, +45] | 98 |
| f_obsnoise | 300 | 25 | sac:pure@200x50/seed0 | 64 | +13.34 [+11.26, +15.56] | -3 [-8, +0] | 3 |
| f_obsnoise | 300 | 25 | base:pure@200x50/seed0 | 64 | +45.70 [+40.37, +50.76] | -3 [-8, +0] | 2 |
| f_net | 300 | 25 | lead | 64 | -0.18 [-0.84, +0.41] | -2 [-5, +0] | 48 |
| f_net | 300 | 25 | oracle | 64 | -6.54 [-7.46, -5.63] | +83 [+73, +92] | 98 |
| f_net | 300 | 25 | sac:residual_jpf@200x50/seed0 | 64 | +1.94 [+1.11, +2.72] | -2 [-5, +0] | 28 |
| f_net | 300 | 25 | base:residual_jpf@200x50/seed0 | 64 | -0.30 [-1.14, +0.58] | -2 [-5, +0] | 52 |
| f_net | 300 | 25 | sac:pure@200x50/seed0 | 64 | +21.24 [+17.76, +24.62] | -2 [-5, +0] | 5 |
| f_net | 300 | 25 | base:pure@200x50/seed0 | 64 | +48.26 [+43.05, +53.60] | -2 [-5, +0] | 2 |
| f_spikes | 300 | 25 | lead | 64 | +0.22 [-0.09, +0.48] | -20 [-34, -6] | 28 |
| f_spikes | 300 | 25 | oracle | 64 | -1.21 [-1.51, -0.94] | +50 [+38, +62] | 86 |
| f_spikes | 300 | 25 | sac:residual_jpf@200x50/seed0 | 64 | -0.15 [-0.38, +0.08] | +14 [+3, +27] | 62 |
| f_spikes | 300 | 25 | base:residual_jpf@200x50/seed0 | 64 | -0.46 [-0.75, -0.19] | +20 [+6, +34] | 58 |
| f_spikes | 300 | 25 | sac:pure@200x50/seed0 | 64 | +1.35 [+0.81, +1.94] | -34 [-47, -22] | 23 |
| f_spikes | 300 | 25 | base:pure@200x50/seed0 | 64 | +39.94 [+34.41, +45.62] | -45 [-58, -34] | 0 |
| realistic | 300 | 25 | lead | 64 | +0.45 [+0.18, +0.71] | -20 [-34, -6] | 31 |
| realistic | 300 | 25 | oracle | 64 | -1.10 [-1.36, -0.85] | +48 [+36, +61] | 91 |
| realistic | 300 | 25 | sac:residual_jpf@200x50/seed0 | 64 | -0.03 [-0.34, +0.25] | +5 [-9, +20] | 41 |
| realistic | 300 | 25 | base:residual_jpf@200x50/seed0 | 64 | +0.26 [-0.09, +0.64] | -5 [-22, +12] | 44 |
| realistic | 300 | 25 | sac:pure@200x50/seed0 | 64 | +1.60 [+1.01, +2.27] | -36 [-50, -22] | 19 |
| realistic | 300 | 25 | base:pure@200x50/seed0 | 64 | +35.40 [+30.88, +40.11] | -47 [-59, -34] | 2 |


## Full tables


### s_none

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | s_none | 100 | 10 | lead | 9.54 | 20.30 | 0 | [0, 0] | 8 % | 50 % | 18 % | 82 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_none | 100 | 10 | jpf | 7.62 | 17.35 | 3 | [0, 8] | 16 % | 39 % | 30 % | 70 % | 0 % | 56 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_none | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 101 |
| 5.5 ms | s_none | 100 | 10 | sac:residual_jpf@200x50/seed0 | 4.54 | 11.96 | 3 | [0, 8] | 17 % | 52 % | 39 % | 36 % | 24 % | 57 | 0.6 | 0.1 | 115 |
| 5.5 ms | s_none | 100 | 10 | base:residual_jpf@200x50/seed0 | 8.60 | 18.49 | 2 | [0, 5] | 17 % | 43 % | 26 % | 74 % | 0 % | 56 | 0.6 | 0.1 | 120 |
| 5.5 ms | s_none | 100 | 10 | sac:pure@200x50/seed0 | 20.22 | 53.09 | 0 | [0, 0] | 5 % | 24 % | 18 % | 82 % | 0 % | nan | nan | 0.1 | 123 |
| 5.5 ms | s_none | 100 | 10 | base:pure@200x50/seed0 | 67.88 | 91.64 | 0 | [0, 0] | 4 % | 14 % | 7 % | 93 % | 0 % | nan | nan | 0.1 | 459 |
| 5.5 ms | s_none | 200 | 50 | lead | 1.65 | 3.01 | 28 | [17, 39] | 3 % | 93 % | 5 % | 95 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_none | 200 | 50 | jpf | 0.43 | 1.34 | 89 | [81, 95] | 40 % | 96 % | 41 % | 59 % | 0 % | 61 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_none | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 328 |
| 5.5 ms | s_none | 200 | 50 | sac:residual_jpf@200x50/seed0 | 0.59 | 1.34 | 78 | [69, 88] | 16 % | 88 % | 41 % | 8 % | 52 % | 62 | 0.6 | 0.1 | 497 |
| 5.5 ms | s_none | 200 | 50 | base:residual_jpf@200x50/seed0 | 0.72 | 2.48 | 72 | [61, 83] | 36 % | 94 % | 37 % | 63 % | 0 % | 61 | 0.6 | 0.1 | 465 |
| 5.5 ms | s_none | 200 | 50 | sac:pure@200x50/seed0 | 1.42 | 2.34 | 27 | [16, 38] | 8 % | 90 % | 17 % | 83 % | 0 % | nan | nan | 0.1 | 444 |
| 5.5 ms | s_none | 200 | 50 | base:pure@200x50/seed0 | 40.27 | 68.36 | 2 | [0, 5] | 2 % | 8 % | 15 % | 85 % | 0 % | nan | nan | 0.1 | 965 |
| 5.5 ms | s_none | 300 | 25 | lead | 1.39 | 2.12 | 31 | [20, 42] | 7 % | 88 % | 5 % | 95 % | 0 % | 66 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_none | 300 | 25 | jpf | 1.07 | 2.70 | 59 | [47, 70] | 10 % | 65 % | 16 % | 84 % | 0 % | 63 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_none | 300 | 25 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 983 |
| 5.5 ms | s_none | 300 | 25 | sac:residual_jpf@200x50/seed0 | 0.50 | 1.11 | 89 | [81, 97] | 20 % | 88 % | 37 % | 17 % | 46 % | 63 | 0.6 | 0.1 | 1500 |
| 5.5 ms | s_none | 300 | 25 | base:residual_jpf@200x50/seed0 | 0.97 | 2.54 | 64 | [52, 75] | 10 % | 74 % | 19 % | 81 % | 0 % | 63 | 0.6 | 0.1 | 1656 |
| 5.5 ms | s_none | 300 | 25 | sac:pure@200x50/seed0 | 2.11 | 6.77 | 25 | [14, 36] | 6 % | 49 % | 19 % | 81 % | 0 % | nan | nan | 0.1 | 1821 |
| 5.5 ms | s_none | 300 | 25 | base:pure@200x50/seed0 | 41.19 | 72.72 | 5 | [0, 9] | 1 % | 5 % | 13 % | 87 % | 0 % | nan | nan | 0.1 | 1534 |


### s_tight

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | s_tight | 100 | 10 | lead | 9.42 | 17.58 | 2 | [0, 5] | 8 % | 47 % | 20 % | 80 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_tight | 100 | 10 | jpf | 8.39 | 18.64 | 5 | [0, 11] | 15 % | 39 % | 32 % | 68 % | 0 % | 56 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_tight | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 78 |
| 5.5 ms | s_tight | 100 | 10 | sac:residual_jpf@200x50/seed0 | 6.22 | 15.42 | 3 | [0, 8] | 19 % | 50 % | 30 % | 45 % | 25 % | 57 | 0.6 | 0.1 | 145 |
| 5.5 ms | s_tight | 100 | 10 | base:residual_jpf@200x50/seed0 | 8.78 | 16.34 | 0 | [0, 0] | 16 % | 39 % | 28 % | 72 % | 0 % | 56 | 0.6 | 0.1 | 109 |
| 5.5 ms | s_tight | 100 | 10 | sac:pure@200x50/seed0 | 19.66 | 49.14 | 0 | [0, 0] | 5 % | 24 % | 18 % | 82 % | 0 % | nan | nan | 0.1 | 127 |
| 5.5 ms | s_tight | 100 | 10 | base:pure@200x50/seed0 | 68.00 | 91.07 | 0 | [0, 0] | 4 % | 14 % | 7 % | 93 % | 0 % | nan | nan | 0.1 | 515 |
| 5.5 ms | s_tight | 200 | 50 | lead | 1.76 | 3.18 | 23 | [12, 34] | 4 % | 89 % | 6 % | 94 % | 0 % | 66 | 0.6 | 0.1 | 1 |
| 5.5 ms | s_tight | 200 | 50 | jpf | 0.81 | 2.58 | 72 | [61, 83] | 36 % | 92 % | 45 % | 55 % | 0 % | 61 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_tight | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 284 |
| 5.5 ms | s_tight | 200 | 50 | sac:residual_jpf@200x50/seed0 | 0.61 | 1.51 | 75 | [64, 84] | 14 % | 86 % | 37 % | 12 % | 52 % | 62 | 0.6 | 0.1 | 446 |
| 5.5 ms | s_tight | 200 | 50 | base:residual_jpf@200x50/seed0 | 0.65 | 1.84 | 75 | [64, 84] | 32 % | 91 % | 40 % | 60 % | 0 % | 61 | 0.6 | 0.1 | 551 |
| 5.5 ms | s_tight | 200 | 50 | sac:pure@200x50/seed0 | 1.38 | 2.65 | 31 | [20, 44] | 10 % | 90 % | 15 % | 85 % | 0 % | nan | nan | 0.1 | 519 |
| 5.5 ms | s_tight | 200 | 50 | base:pure@200x50/seed0 | 40.08 | 68.91 | 3 | [0, 8] | 2 % | 9 % | 15 % | 85 % | 0 % | nan | nan | 0.1 | 934 |
| 5.5 ms | s_tight | 300 | 25 | lead | 1.30 | 2.32 | 33 | [22, 45] | 7 % | 89 % | 6 % | 94 % | 0 % | 66 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_tight | 300 | 25 | jpf | 1.13 | 2.75 | 58 | [45, 70] | 11 % | 65 % | 17 % | 83 % | 0 % | 62 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_tight | 300 | 25 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 100 % | 0 % | nan | nan | 0.1 | 973 |
| 5.5 ms | s_tight | 300 | 25 | sac:residual_jpf@200x50/seed0 | 0.58 | 1.22 | 83 | [73, 91] | 20 % | 84 % | 38 % | 22 % | 41 % | 63 | 0.6 | 0.1 | 1453 |
| 5.5 ms | s_tight | 300 | 25 | base:residual_jpf@200x50/seed0 | 0.65 | 1.78 | 75 | [64, 84] | 20 % | 71 % | 35 % | 65 % | 0 % | 63 | 0.6 | 0.1 | 1686 |
| 5.5 ms | s_tight | 300 | 25 | sac:pure@200x50/seed0 | 2.12 | 5.44 | 23 | [12, 34] | 6 % | 49 % | 19 % | 81 % | 0 % | nan | nan | 0.1 | 1769 |
| 5.5 ms | s_tight | 300 | 25 | base:pure@200x50/seed0 | 41.21 | 74.56 | 5 | [0, 9] | 1 % | 5 % | 13 % | 87 % | 0 % | nan | nan | 0.1 | 1586 |


### s_nominal

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | s_nominal | 100 | 10 | lead | 9.44 | 19.31 | 0 | [0, 0] | 8 % | 46 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_nominal | 100 | 10 | jpf | 9.05 | 18.54 | 3 | [0, 8] | 15 % | 39 % | 29 % | 71 % | 0 % | 56 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_nominal | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 108 |
| 5.5 ms | s_nominal | 100 | 10 | sac:residual_jpf@200x50/seed0 | 6.61 | 14.77 | 2 | [0, 5] | 18 % | 52 % | 28 % | 53 % | 19 % | 56 | 0.6 | 0.1 | 128 |
| 5.5 ms | s_nominal | 100 | 10 | base:residual_jpf@200x50/seed0 | 10.20 | 21.85 | 3 | [0, 8] | 16 % | 44 % | 28 % | 72 % | 0 % | 55 | 0.6 | 0.1 | 126 |
| 5.5 ms | s_nominal | 100 | 10 | sac:pure@200x50/seed0 | 20.62 | 52.75 | 0 | [0, 0] | 5 % | 24 % | 19 % | 81 % | 0 % | nan | nan | 0.1 | 144 |
| 5.5 ms | s_nominal | 100 | 10 | base:pure@200x50/seed0 | 67.78 | 89.60 | 0 | [0, 0] | 4 % | 14 % | 7 % | 93 % | 0 % | nan | nan | 0.1 | 460 |
| 5.5 ms | s_nominal | 200 | 50 | lead | 1.85 | 3.32 | 25 | [16, 36] | 4 % | 85 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_nominal | 200 | 50 | jpf | 0.96 | 2.98 | 61 | [48, 73] | 35 % | 79 % | 38 % | 62 % | 0 % | 61 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_nominal | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 315 |
| 5.5 ms | s_nominal | 200 | 50 | sac:residual_jpf@200x50/seed0 | 1.19 | 3.63 | 59 | [47, 70] | 20 % | 77 % | 24 % | 50 % | 26 % | 61 | 0.6 | 0.1 | 521 |
| 5.5 ms | s_nominal | 200 | 50 | base:residual_jpf@200x50/seed0 | 1.03 | 3.32 | 59 | [48, 70] | 29 % | 75 % | 36 % | 64 % | 0 % | 61 | 0.6 | 0.1 | 527 |
| 5.5 ms | s_nominal | 200 | 50 | sac:pure@200x50/seed0 | 1.40 | 2.82 | 30 | [19, 41] | 10 % | 88 % | 15 % | 85 % | 0 % | nan | nan | 0.1 | 504 |
| 5.5 ms | s_nominal | 200 | 50 | base:pure@200x50/seed0 | 39.84 | 68.54 | 3 | [0, 8] | 2 % | 9 % | 15 % | 85 % | 0 % | nan | nan | 0.1 | 964 |
| 5.5 ms | s_nominal | 300 | 25 | lead | 1.43 | 2.75 | 30 | [19, 41] | 7 % | 79 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_nominal | 300 | 25 | jpf | 1.22 | 3.35 | 50 | [38, 62] | 11 % | 59 % | 19 % | 81 % | 0 % | 62 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_nominal | 300 | 25 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 1016 |
| 5.5 ms | s_nominal | 300 | 25 | sac:residual_jpf@200x50/seed0 | 1.18 | 3.31 | 47 | [34, 59] | 10 % | 64 % | 22 % | 52 % | 27 % | 63 | 0.6 | 0.1 | 1442 |
| 5.5 ms | s_nominal | 300 | 25 | base:residual_jpf@200x50/seed0 | 0.82 | 2.32 | 66 | [53, 77] | 23 % | 72 % | 37 % | 63 % | 0 % | 63 | 0.6 | 0.1 | 1660 |
| 5.5 ms | s_nominal | 300 | 25 | sac:pure@200x50/seed0 | 2.28 | 6.19 | 17 | [8, 27] | 5 % | 46 % | 20 % | 80 % | 0 % | nan | nan | 0.1 | 1758 |
| 5.5 ms | s_nominal | 300 | 25 | base:pure@200x50/seed0 | 41.20 | 74.08 | 5 | [0, 9] | 1 % | 5 % | 13 % | 87 % | 0 % | nan | nan | 0.1 | 1624 |


### s_relaxed

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | s_relaxed | 100 | 10 | lead | 10.74 | 24.23 | 0 | [0, 0] | 7 % | 41 % | 18 % | 82 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_relaxed | 100 | 10 | jpf | 10.67 | 26.93 | 2 | [0, 5] | 12 % | 37 % | 23 % | 77 % | 0 % | 56 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_relaxed | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 143 |
| 5.5 ms | s_relaxed | 100 | 10 | sac:residual_jpf@200x50/seed0 | 8.18 | 17.62 | 2 | [0, 5] | 16 % | 48 % | 25 % | 52 % | 23 % | 56 | 0.6 | 0.1 | 123 |
| 5.5 ms | s_relaxed | 100 | 10 | base:residual_jpf@200x50/seed0 | 10.05 | 22.50 | 0 | [0, 0] | 8 % | 37 % | 22 % | 78 % | 0 % | 59 | 0.6 | 0.1 | 143 |
| 5.5 ms | s_relaxed | 100 | 10 | sac:pure@200x50/seed0 | 20.51 | 48.26 | 0 | [0, 0] | 4 % | 23 % | 19 % | 81 % | 0 % | nan | nan | 0.1 | 167 |
| 5.5 ms | s_relaxed | 100 | 10 | base:pure@200x50/seed0 | 66.96 | 90.84 | 0 | [0, 0] | 4 % | 14 % | 7 % | 93 % | 0 % | nan | nan | 0.1 | 528 |
| 5.5 ms | s_relaxed | 200 | 50 | lead | 2.53 | 5.49 | 16 | [8, 25] | 4 % | 63 % | 10 % | 90 % | 0 % | 66 | 0.6 | 0.1 | 1 |
| 5.5 ms | s_relaxed | 200 | 50 | jpf | 2.35 | 6.30 | 30 | [19, 41] | 20 % | 57 % | 26 % | 74 % | 0 % | 61 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_relaxed | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 360 |
| 5.5 ms | s_relaxed | 200 | 50 | sac:residual_jpf@200x50/seed0 | 1.76 | 4.13 | 41 | [30, 53] | 12 % | 48 % | 25 % | 39 % | 36 % | 61 | 0.6 | 0.1 | 508 |
| 5.5 ms | s_relaxed | 200 | 50 | base:residual_jpf@200x50/seed0 | 2.56 | 6.99 | 23 | [14, 34] | 15 % | 62 % | 17 % | 83 % | 0 % | 62 | 0.6 | 0.1 | 546 |
| 5.5 ms | s_relaxed | 200 | 50 | sac:pure@200x50/seed0 | 1.75 | 2.98 | 22 | [12, 33] | 7 % | 73 % | 19 % | 81 % | 0 % | nan | nan | 0.1 | 512 |
| 5.5 ms | s_relaxed | 200 | 50 | base:pure@200x50/seed0 | 39.56 | 67.22 | 2 | [0, 5] | 2 % | 9 % | 15 % | 85 % | 0 % | nan | nan | 0.1 | 1022 |
| 5.5 ms | s_relaxed | 300 | 25 | lead | 2.13 | 4.18 | 14 | [6, 23] | 4 % | 59 % | 10 % | 90 % | 0 % | 66 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_relaxed | 300 | 25 | jpf | 1.68 | 3.99 | 34 | [23, 45] | 12 % | 50 % | 20 % | 80 % | 0 % | 63 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_relaxed | 300 | 25 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 100 % | 100 % | 0 % | 100 % | 0 % | nan | nan | 0.1 | 1078 |
| 5.5 ms | s_relaxed | 300 | 25 | sac:residual_jpf@200x50/seed0 | 1.96 | 4.09 | 34 | [23, 45] | 12 % | 46 % | 20 % | 57 % | 23 % | 64 | 0.6 | 0.1 | 1717 |
| 5.5 ms | s_relaxed | 300 | 25 | base:residual_jpf@200x50/seed0 | 1.44 | 3.88 | 50 | [38, 61] | 17 % | 50 % | 26 % | 74 % | 0 % | 63 | 0.5 | 0.1 | 1819 |
| 5.5 ms | s_relaxed | 300 | 25 | sac:pure@200x50/seed0 | 2.43 | 6.78 | 19 | [9, 30] | 5 % | 44 % | 21 % | 79 % | 0 % | nan | nan | 0.1 | 1867 |
| 5.5 ms | s_relaxed | 300 | 25 | base:pure@200x50/seed0 | 40.50 | 73.03 | 5 | [0, 9] | 1 % | 5 % | 13 % | 87 % | 0 % | nan | nan | 0.1 | 1585 |


### s_heavy

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | s_heavy | 100 | 10 | lead | 11.89 | 25.65 | 0 | [0, 0] | 7 % | 38 % | 18 % | 82 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_heavy | 100 | 10 | jpf | 12.33 | 27.52 | 0 | [0, 0] | 10 % | 34 % | 24 % | 76 % | 0 % | 57 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_heavy | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 143 |
| 5.5 ms | s_heavy | 100 | 10 | sac:residual_jpf@200x50/seed0 | 11.06 | 25.20 | 0 | [0, 0] | 12 % | 40 % | 25 % | 56 % | 20 % | 58 | 0.6 | 0.1 | 151 |
| 5.5 ms | s_heavy | 100 | 10 | base:residual_jpf@200x50/seed0 | 12.58 | 27.75 | 0 | [0, 0] | 7 % | 34 % | 21 % | 79 % | 0 % | 57 | 0.6 | 0.1 | 136 |
| 5.5 ms | s_heavy | 100 | 10 | sac:pure@200x50/seed0 | 21.06 | 49.28 | 0 | [0, 0] | 5 % | 25 % | 19 % | 81 % | 0 % | nan | nan | 0.1 | 163 |
| 5.5 ms | s_heavy | 100 | 10 | base:pure@200x50/seed0 | 66.58 | 89.93 | 0 | [0, 0] | 4 % | 14 % | 7 % | 93 % | 0 % | nan | nan | 0.1 | 512 |
| 5.5 ms | s_heavy | 200 | 50 | lead | 2.65 | 5.49 | 12 | [5, 22] | 3 % | 60 % | 11 % | 89 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_heavy | 200 | 50 | jpf | 2.63 | 6.16 | 17 | [8, 27] | 11 % | 52 % | 16 % | 84 % | 0 % | 62 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_heavy | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 424 |
| 5.5 ms | s_heavy | 200 | 50 | sac:residual_jpf@200x50/seed0 | 2.58 | 7.00 | 25 | [14, 36] | 8 % | 45 % | 18 % | 56 % | 26 % | 62 | 0.6 | 0.1 | 565 |
| 5.5 ms | s_heavy | 200 | 50 | base:residual_jpf@200x50/seed0 | 2.83 | 6.81 | 20 | [11, 31] | 16 % | 52 % | 23 % | 77 % | 0 % | 61 | 0.6 | 0.1 | 616 |
| 5.5 ms | s_heavy | 200 | 50 | sac:pure@200x50/seed0 | 1.78 | 3.82 | 25 | [16, 36] | 6 % | 68 % | 22 % | 78 % | 0 % | nan | nan | 0.1 | 523 |
| 5.5 ms | s_heavy | 200 | 50 | base:pure@200x50/seed0 | 38.82 | 67.71 | 3 | [0, 8] | 2 % | 9 % | 15 % | 85 % | 0 % | nan | nan | 0.1 | 1088 |
| 5.5 ms | s_heavy | 300 | 25 | lead | 2.43 | 4.68 | 11 | [3, 19] | 6 % | 50 % | 12 % | 88 % | 0 % | 66 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_heavy | 300 | 25 | jpf | 2.33 | 5.99 | 19 | [9, 28] | 11 % | 48 % | 18 % | 82 % | 0 % | 63 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_heavy | 300 | 25 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 1044 |
| 5.5 ms | s_heavy | 300 | 25 | sac:residual_jpf@200x50/seed0 | 2.95 | 7.39 | 16 | [8, 25] | 8 % | 42 % | 17 % | 60 % | 23 % | 64 | 0.6 | 0.1 | 2004 |
| 5.5 ms | s_heavy | 300 | 25 | base:residual_jpf@200x50/seed0 | 2.27 | 6.86 | 30 | [19, 41] | 11 % | 43 % | 20 % | 80 % | 0 % | 63 | 0.6 | 0.1 | 2057 |
| 5.5 ms | s_heavy | 300 | 25 | sac:pure@200x50/seed0 | 2.84 | 8.29 | 12 | [5, 22] | 5 % | 40 % | 20 % | 80 % | 0 % | nan | nan | 0.1 | 1929 |
| 5.5 ms | s_heavy | 300 | 25 | base:pure@200x50/seed0 | 40.19 | 71.45 | 5 | [0, 9] | 1 % | 5 % | 13 % | 87 % | 0 % | nan | nan | 0.1 | 1653 |


### s_extreme

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | s_extreme | 100 | 10 | lead | 13.83 | 26.02 | 0 | [0, 0] | 7 % | 33 % | 15 % | 85 % | 0 % | 67 | 0.6 | 0.1 | 1 |
| 5.5 ms | s_extreme | 100 | 10 | jpf | 14.01 | 24.78 | 0 | [0, 0] | 7 % | 31 % | 18 % | 82 % | 0 % | 62 | 0.6 | 0.1 | 1 |
| 5.5 ms | s_extreme | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 388 |
| 5.5 ms | s_extreme | 100 | 10 | sac:residual_jpf@200x50/seed0 | 15.83 | 32.48 | 0 | [0, 0] | 7 % | 31 % | 19 % | 59 % | 22 % | 62 | 0.6 | 0.1 | 150 |
| 5.5 ms | s_extreme | 100 | 10 | base:residual_jpf@200x50/seed0 | 14.59 | 30.15 | 0 | [0, 0] | 6 % | 32 % | 18 % | 82 % | 0 % | 63 | 0.6 | 0.1 | 233 |
| 5.5 ms | s_extreme | 100 | 10 | sac:pure@200x50/seed0 | 23.99 | 49.80 | 0 | [0, 0] | 5 % | 22 % | 18 % | 82 % | 0 % | nan | nan | 0.1 | 180 |
| 5.5 ms | s_extreme | 100 | 10 | base:pure@200x50/seed0 | 63.67 | 86.58 | 0 | [0, 0] | 4 % | 14 % | 8 % | 92 % | 0 % | nan | nan | 0.1 | 710 |
| 5.5 ms | s_extreme | 200 | 50 | lead | 5.48 | 10.94 | 2 | [0, 5] | 3 % | 32 % | 12 % | 88 % | 0 % | 67 | 0.6 | 0.1 | 1 |
| 5.5 ms | s_extreme | 200 | 50 | jpf | 5.46 | 11.15 | 3 | [0, 8] | 3 % | 31 % | 13 % | 87 % | 0 % | 65 | 0.6 | 0.1 | 1 |
| 5.5 ms | s_extreme | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 912 |
| 5.5 ms | s_extreme | 200 | 50 | sac:residual_jpf@200x50/seed0 | 5.36 | 11.51 | 6 | [2, 12] | 3 % | 27 % | 16 % | 58 % | 26 % | 66 | 0.6 | 0.1 | 631 |
| 5.5 ms | s_extreme | 200 | 50 | base:residual_jpf@200x50/seed0 | 5.14 | 10.65 | 5 | [0, 11] | 4 % | 33 % | 15 % | 85 % | 0 % | 65 | 0.6 | 0.1 | 823 |
| 5.5 ms | s_extreme | 200 | 50 | sac:pure@200x50/seed0 | 4.02 | 8.48 | 11 | [5, 19] | 4 % | 33 % | 22 % | 78 % | 0 % | nan | nan | 0.1 | 666 |
| 5.5 ms | s_extreme | 200 | 50 | base:pure@200x50/seed0 | 37.05 | 65.42 | 3 | [0, 8] | 2 % | 9 % | 16 % | 84 % | 0 % | nan | nan | 0.1 | 1444 |
| 5.5 ms | s_extreme | 300 | 25 | lead | 5.10 | 10.16 | 8 | [2, 14] | 4 % | 26 % | 12 % | 88 % | 0 % | 67 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_extreme | 300 | 25 | jpf | 5.18 | 11.66 | 8 | [2, 14] | 4 % | 25 % | 15 % | 85 % | 0 % | 66 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_extreme | 300 | 25 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 100 % | 0 % | nan | nan | 0.1 | 1783 |
| 5.5 ms | s_extreme | 300 | 25 | sac:residual_jpf@200x50/seed0 | 5.76 | 11.63 | 3 | [0, 8] | 3 % | 21 % | 14 % | 64 % | 22 % | 66 | 0.6 | 0.1 | 2578 |
| 5.5 ms | s_extreme | 300 | 25 | base:residual_jpf@200x50/seed0 | 5.23 | 10.23 | 5 | [0, 9] | 2 % | 22 % | 14 % | 86 % | 0 % | 66 | 0.6 | 0.1 | 2944 |
| 5.5 ms | s_extreme | 300 | 25 | sac:pure@200x50/seed0 | 5.36 | 13.41 | 9 | [3, 17] | 4 % | 25 % | 18 % | 82 % | 0 % | nan | nan | 0.1 | 2073 |
| 5.5 ms | s_extreme | 300 | 25 | base:pure@200x50/seed0 | 38.03 | 67.26 | 5 | [0, 9] | 1 % | 5 % | 13 % | 87 % | 0 % | nan | nan | 0.1 | 2253 |


### f_jitter

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | f_jitter | 100 | 10 | lead | 10.82 | 22.55 | 0 | [0, 0] | 8 % | 42 % | 21 % | 79 % | 0 % | 66 | 0.6 | 0.1 | 4 |
| 5.5 ms | f_jitter | 100 | 10 | jpf | 10.42 | 19.13 | 2 | [0, 5] | 13 % | 35 % | 28 % | 72 % | 0 % | 56 | 0.6 | 0.1 | 4 |
| 5.5 ms | f_jitter | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 109 |
| 5.5 ms | f_jitter | 100 | 10 | sac:residual_jpf@200x50/seed0 | 8.72 | 20.76 | 2 | [0, 5] | 14 % | 40 % | 32 % | 46 % | 21 % | 57 | 0.6 | 0.1 | 133 |
| 5.5 ms | f_jitter | 100 | 10 | base:residual_jpf@200x50/seed0 | 10.93 | 24.78 | 2 | [0, 5] | 13 % | 36 % | 30 % | 70 % | 0 % | 56 | 0.6 | 0.1 | 118 |
| 5.5 ms | f_jitter | 100 | 10 | sac:pure@200x50/seed0 | 24.24 | 49.61 | 0 | [0, 0] | 5 % | 21 % | 18 % | 82 % | 0 % | nan | nan | 0.1 | 180 |
| 5.5 ms | f_jitter | 100 | 10 | base:pure@200x50/seed0 | 67.95 | 92.13 | 0 | [0, 0] | 4 % | 14 % | 7 % | 93 % | 0 % | nan | nan | 0.1 | 815 |
| 5.5 ms | f_jitter | 200 | 50 | lead | 2.08 | 3.65 | 11 | [3, 19] | 6 % | 80 % | 9 % | 91 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | f_jitter | 200 | 50 | jpf | 1.51 | 3.89 | 39 | [28, 52] | 27 % | 77 % | 33 % | 67 % | 0 % | 61 | 0.6 | 0.1 | 0 |
| 5.5 ms | f_jitter | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 328 |
| 5.5 ms | f_jitter | 200 | 50 | sac:residual_jpf@200x50/seed0 | 1.35 | 3.10 | 38 | [27, 50] | 12 % | 61 % | 30 % | 33 % | 37 % | 61 | 0.6 | 0.1 | 507 |
| 5.5 ms | f_jitter | 200 | 50 | base:residual_jpf@200x50/seed0 | 1.78 | 4.77 | 30 | [19, 41] | 24 % | 71 % | 27 % | 73 % | 0 % | 61 | 0.6 | 0.1 | 575 |
| 5.5 ms | f_jitter | 200 | 50 | sac:pure@200x50/seed0 | 2.14 | 4.49 | 17 | [8, 27] | 6 % | 65 % | 18 % | 82 % | 0 % | nan | nan | 0.1 | 596 |
| 5.5 ms | f_jitter | 200 | 50 | base:pure@200x50/seed0 | 40.42 | 69.53 | 3 | [0, 8] | 2 % | 9 % | 15 % | 85 % | 0 % | nan | nan | 0.1 | 1646 |
| 5.5 ms | f_jitter | 300 | 25 | lead | 1.60 | 2.90 | 23 | [14, 34] | 7 % | 75 % | 10 % | 90 % | 0 % | 66 | 0.6 | 0.1 | 5 |
| 5.5 ms | f_jitter | 300 | 25 | jpf | 1.02 | 2.90 | 50 | [38, 62] | 17 % | 63 % | 36 % | 64 % | 0 % | 63 | 0.6 | 0.1 | 5 |
| 5.5 ms | f_jitter | 300 | 25 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 1081 |
| 5.5 ms | f_jitter | 300 | 25 | sac:residual_jpf@200x50/seed0 | 1.70 | 3.44 | 31 | [20, 44] | 10 % | 55 % | 21 % | 58 % | 21 % | 64 | 0.6 | 0.1 | 1882 |
| 5.5 ms | f_jitter | 300 | 25 | base:residual_jpf@200x50/seed0 | 1.03 | 2.62 | 56 | [44, 69] | 17 % | 57 % | 32 % | 68 % | 0 % | 63 | 0.6 | 0.1 | 1847 |
| 5.5 ms | f_jitter | 300 | 25 | sac:pure@200x50/seed0 | 4.22 | 13.46 | 9 | [3, 17] | 5 % | 30 % | 18 % | 82 % | 0 % | nan | nan | 0.1 | 2083 |
| 5.5 ms | f_jitter | 300 | 25 | base:pure@200x50/seed0 | 41.27 | 73.11 | 3 | [0, 8] | 1 % | 5 % | 13 % | 87 % | 0 % | nan | nan | 0.1 | 2545 |


### f_rxslow

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | f_rxslow | 100 | 10 | lead | 9.95 | 21.43 | 2 | [0, 5] | 6 % | 43 % | 16 % | 84 % | 0 % | 73 | 7.4 | 7.5 | 3711 |
| 5.5 ms | f_rxslow | 100 | 10 | jpf | 9.20 | 25.54 | 3 | [0, 8] | 13 % | 36 % | 27 % | 73 % | 0 % | 63 | 7.4 | 7.6 | 3714 |
| 5.5 ms | f_rxslow | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 7.2 | 3727 |
| 5.5 ms | f_rxslow | 100 | 10 | sac:residual_jpf@200x50/seed0 | 6.97 | 15.47 | 3 | [0, 8] | 14 % | 42 % | 35 % | 42 % | 23 % | 64 | 7.0 | 7.2 | 3746 |
| 5.5 ms | f_rxslow | 100 | 10 | base:residual_jpf@200x50/seed0 | 8.78 | 19.98 | 3 | [0, 8] | 12 % | 34 % | 27 % | 73 % | 0 % | 63 | 7.0 | 7.2 | 3748 |
| 5.5 ms | f_rxslow | 100 | 10 | sac:pure@200x50/seed0 | 35.40 | 62.68 | 0 | [0, 0] | 4 % | 18 % | 13 % | 87 % | 0 % | nan | nan | 7.2 | 3747 |
| 5.5 ms | f_rxslow | 100 | 10 | base:pure@200x50/seed0 | 66.77 | 91.12 | 0 | [0, 0] | 4 % | 14 % | 6 % | 94 % | 0 % | nan | nan | 8.0 | 3753 |
| 5.5 ms | f_rxslow | 200 | 50 | lead | 2.02 | 3.85 | 19 | [9, 28] | 4 % | 77 % | 10 % | 90 % | 0 % | 72 | 6.8 | 6.7 | 5854 |
| 5.5 ms | f_rxslow | 200 | 50 | jpf | 1.17 | 4.26 | 55 | [44, 67] | 17 % | 56 % | 32 % | 68 % | 0 % | 67 | 6.8 | 6.7 | 5855 |
| 5.5 ms | f_rxslow | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 6.3 | 5938 |
| 5.5 ms | f_rxslow | 200 | 50 | sac:residual_jpf@200x50/seed0 | 1.12 | 2.34 | 48 | [36, 61] | 10 % | 65 % | 27 % | 25 % | 48 % | 67 | 6.5 | 6.4 | 5927 |
| 5.5 ms | f_rxslow | 200 | 50 | base:residual_jpf@200x50/seed0 | 0.95 | 2.68 | 55 | [42, 67] | 18 % | 64 % | 31 % | 69 % | 0 % | 67 | 6.4 | 6.4 | 5953 |
| 5.5 ms | f_rxslow | 200 | 50 | sac:pure@200x50/seed0 | 5.28 | 15.69 | 16 | [8, 25] | 4 % | 30 % | 19 % | 81 % | 0 % | nan | nan | 6.3 | 5914 |
| 5.5 ms | f_rxslow | 200 | 50 | base:pure@200x50/seed0 | 37.05 | 70.13 | 3 | [0, 8] | 2 % | 7 % | 12 % | 88 % | 0 % | nan | nan | 6.4 | 5921 |
| 5.5 ms | f_rxslow | 300 | 25 | lead | 1.67 | 2.85 | 16 | [8, 25] | 5 % | 77 % | 7 % | 93 % | 0 % | 74 | 8.0 | 8.2 | 13115 |
| 5.5 ms | f_rxslow | 300 | 25 | jpf | 0.92 | 2.54 | 62 | [50, 73] | 21 % | 79 % | 22 % | 78 % | 0 % | 71 | 8.0 | 8.2 | 13105 |
| 5.5 ms | f_rxslow | 300 | 25 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 100 % | 100 % | 0 % | 100 % | 0 % | nan | nan | 7.9 | 13137 |
| 5.5 ms | f_rxslow | 300 | 25 | sac:residual_jpf@200x50/seed0 | 0.93 | 2.32 | 64 | [52, 75] | 14 % | 63 % | 28 % | 34 % | 39 % | 71 | 7.6 | 7.8 | 13130 |
| 5.5 ms | f_rxslow | 300 | 25 | base:residual_jpf@200x50/seed0 | 0.67 | 1.86 | 75 | [64, 86] | 21 % | 73 % | 31 % | 69 % | 0 % | 71 | 7.6 | 7.8 | 13121 |
| 5.5 ms | f_rxslow | 300 | 25 | sac:pure@200x50/seed0 | 13.43 | 32.90 | 5 | [0, 11] | 2 % | 12 % | 13 % | 87 % | 0 % | nan | nan | 7.8 | 13138 |
| 5.5 ms | f_rxslow | 300 | 25 | base:pure@200x50/seed0 | 45.35 | 76.59 | 6 | [2, 12] | 1 % | 5 % | 10 % | 90 % | 0 % | nan | nan | 9.3 | 13106 |


### f_tickslow

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | f_tickslow | 100 | 10 | lead | 2.88 | 6.33 | 14 | [6, 23] | 21 % | 82 % | 16 % | 84 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | f_tickslow | 100 | 10 | jpf | 1.66 | 4.98 | 41 | [30, 53] | 36 % | 70 % | 49 % | 51 % | 0 % | 58 | 0.6 | 0.1 | 0 |
| 5.5 ms | f_tickslow | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 242 |
| 5.5 ms | f_tickslow | 100 | 10 | sac:residual_jpf@200x50/seed0 | 3.92 | 8.00 | 9 | [3, 16] | 14 % | 59 % | 24 % | 43 % | 33 % | 56 | 0.6 | 0.1 | 266 |
| 5.5 ms | f_tickslow | 100 | 10 | base:residual_jpf@200x50/seed0 | 1.85 | 4.60 | 38 | [25, 50] | 37 % | 77 % | 47 % | 53 % | 0 % | 58 | 0.6 | 0.1 | 272 |
| 5.5 ms | f_tickslow | 100 | 10 | sac:pure@200x50/seed0 | 4.05 | 11.93 | 16 | [8, 25] | 14 % | 54 % | 27 % | 73 % | 0 % | nan | nan | 0.1 | 292 |
| 5.5 ms | f_tickslow | 100 | 10 | base:pure@200x50/seed0 | 42.39 | 70.70 | 2 | [0, 5] | 4 % | 15 % | 18 % | 82 % | 0 % | nan | nan | 0.1 | 705 |
| 5.5 ms | f_tickslow | 200 | 50 | lead | 0.90 | 2.32 | 62 | [52, 73] | 10 % | 92 % | 13 % | 87 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | f_tickslow | 200 | 50 | jpf | 0.24 | 1.10 | 94 | [88, 98] | 25 % | 71 % | 42 % | 58 % | 0 % | 62 | 0.6 | 0.1 | 0 |
| 5.5 ms | f_tickslow | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 632 |
| 5.5 ms | f_tickslow | 200 | 50 | sac:residual_jpf@200x50/seed0 | 0.38 | 0.98 | 94 | [88, 98] | 14 % | 81 % | 32 % | 20 % | 48 % | 63 | 0.6 | 0.1 | 1099 |
| 5.5 ms | f_tickslow | 200 | 50 | base:residual_jpf@200x50/seed0 | 0.52 | 2.01 | 81 | [72, 91] | 21 % | 88 % | 28 % | 72 % | 0 % | 62 | 0.6 | 0.1 | 1437 |
| 5.5 ms | f_tickslow | 200 | 50 | sac:pure@200x50/seed0 | 0.70 | 1.51 | 66 | [53, 78] | 16 % | 94 % | 18 % | 82 % | 0 % | nan | nan | 0.1 | 1110 |
| 5.5 ms | f_tickslow | 200 | 50 | base:pure@200x50/seed0 | 16.62 | 44.05 | 22 | [12, 33] | 2 % | 8 % | 30 % | 70 % | 0 % | nan | nan | 0.1 | 1640 |
| 5.5 ms | f_tickslow | 300 | 25 | lead | 0.68 | 1.45 | 64 | [52, 75] | 13 % | 93 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | f_tickslow | 300 | 25 | jpf | 0.22 | 0.87 | 95 | [89, 100] | 26 % | 80 % | 36 % | 64 % | 0 % | 64 | 0.6 | 0.1 | 0 |
| 5.5 ms | f_tickslow | 300 | 25 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 1565 |
| 5.5 ms | f_tickslow | 300 | 25 | sac:residual_jpf@200x50/seed0 | 0.29 | 0.67 | 97 | [92, 100] | 17 % | 86 % | 42 % | 16 % | 43 % | 64 | 0.6 | 0.1 | 3485 |
| 5.5 ms | f_tickslow | 300 | 25 | base:residual_jpf@200x50/seed0 | 0.18 | 0.76 | 98 | [95, 100] | 23 % | 64 % | 32 % | 68 % | 0 % | 64 | 0.5 | 0.1 | 3819 |
| 5.5 ms | f_tickslow | 300 | 25 | sac:pure@200x50/seed0 | 0.70 | 2.24 | 72 | [59, 83] | 16 % | 73 % | 21 % | 79 % | 0 % | nan | nan | 0.1 | 4024 |
| 5.5 ms | f_tickslow | 300 | 25 | base:pure@200x50/seed0 | 16.28 | 43.93 | 23 | [12, 34] | 2 % | 7 % | 35 % | 65 % | 0 % | nan | nan | 0.1 | 2558 |


### f_loss

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | f_loss | 100 | 10 | lead | 9.61 | 17.58 | 3 | [0, 8] | 7 % | 46 % | 18 % | 82 % | 0 % | 66 | 0.6 | 0.1 | 97 |
| 5.5 ms | f_loss | 100 | 10 | jpf | 8.89 | 18.88 | 2 | [0, 5] | 13 % | 38 % | 28 % | 72 % | 0 % | 56 | 0.6 | 0.1 | 97 |
| 5.5 ms | f_loss | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 216 |
| 5.5 ms | f_loss | 100 | 10 | sac:residual_jpf@200x50/seed0 | 6.51 | 16.39 | 2 | [0, 5] | 18 % | 49 % | 29 % | 51 % | 20 % | 56 | 0.6 | 0.1 | 251 |
| 5.5 ms | f_loss | 100 | 10 | base:residual_jpf@200x50/seed0 | 9.56 | 22.75 | 5 | [0, 11] | 15 % | 37 % | 28 % | 72 % | 0 % | 56 | 0.6 | 0.1 | 273 |
| 5.5 ms | f_loss | 100 | 10 | sac:pure@200x50/seed0 | 22.98 | 52.79 | 0 | [0, 0] | 5 % | 23 % | 18 % | 82 % | 0 % | nan | nan | 0.1 | 282 |
| 5.5 ms | f_loss | 100 | 10 | base:pure@200x50/seed0 | 68.05 | 91.28 | 0 | [0, 0] | 4 % | 14 % | 7 % | 93 % | 0 % | nan | nan | 0.1 | 653 |
| 5.5 ms | f_loss | 200 | 50 | lead | 1.99 | 3.99 | 22 | [12, 33] | 5 % | 82 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 229 |
| 5.5 ms | f_loss | 200 | 50 | jpf | 1.08 | 3.01 | 59 | [48, 72] | 32 % | 72 % | 36 % | 64 % | 0 % | 61 | 0.6 | 0.1 | 229 |
| 5.5 ms | f_loss | 200 | 50 | **oracle** | 0.01 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 100 % | 0 % | nan | nan | 0.1 | 567 |
| 5.5 ms | f_loss | 200 | 50 | sac:residual_jpf@200x50/seed0 | 0.99 | 3.03 | 59 | [47, 70] | 17 % | 71 % | 23 % | 42 % | 35 % | 61 | 0.6 | 0.1 | 731 |
| 5.5 ms | f_loss | 200 | 50 | base:residual_jpf@200x50/seed0 | 0.91 | 2.43 | 61 | [48, 72] | 34 % | 83 % | 38 % | 62 % | 0 % | 61 | 0.6 | 0.1 | 771 |
| 5.5 ms | f_loss | 200 | 50 | sac:pure@200x50/seed0 | 2.45 | 4.97 | 8 | [2, 16] | 6 % | 57 % | 18 % | 82 % | 0 % | nan | nan | 0.1 | 795 |
| 5.5 ms | f_loss | 200 | 50 | base:pure@200x50/seed0 | 40.15 | 69.38 | 2 | [0, 5] | 2 % | 9 % | 15 % | 85 % | 0 % | nan | nan | 0.1 | 1343 |
| 5.5 ms | f_loss | 300 | 25 | lead | 1.49 | 2.67 | 28 | [17, 39] | 7 % | 78 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 298 |
| 5.5 ms | f_loss | 300 | 25 | jpf | 0.73 | 2.32 | 73 | [62, 84] | 19 % | 61 % | 32 % | 68 % | 0 % | 63 | 0.6 | 0.1 | 298 |
| 5.5 ms | f_loss | 300 | 25 | **oracle** | 0.01 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 100 % | 0 % | nan | nan | 0.1 | 1394 |
| 5.5 ms | f_loss | 300 | 25 | sac:residual_jpf@200x50/seed0 | 0.77 | 2.19 | 73 | [62, 84] | 18 % | 69 % | 30 % | 40 % | 30 % | 63 | 0.6 | 0.1 | 1874 |
| 5.5 ms | f_loss | 300 | 25 | base:residual_jpf@200x50/seed0 | 0.96 | 2.53 | 64 | [53, 77] | 17 % | 66 % | 32 % | 68 % | 0 % | 63 | 0.6 | 0.1 | 2072 |
| 5.5 ms | f_loss | 300 | 25 | sac:pure@200x50/seed0 | 4.10 | 12.25 | 16 | [8, 25] | 4 % | 31 % | 17 % | 83 % | 0 % | nan | nan | 0.1 | 2326 |
| 5.5 ms | f_loss | 300 | 25 | base:pure@200x50/seed0 | 41.14 | 73.85 | 5 | [0, 9] | 1 % | 5 % | 13 % | 87 % | 0 % | nan | nan | 0.1 | 2077 |


### f_obsnoise

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | f_obsnoise | 100 | 10 | lead | 10.21 | 18.83 | 0 | [0, 0] | 7 % | 45 % | 17 % | 83 % | 0 % | 66 | 0.6 | 0.1 | 4 |
| 5.5 ms | f_obsnoise | 100 | 10 | jpf | 8.78 | 21.07 | 3 | [0, 8] | 14 % | 37 % | 27 % | 73 % | 0 % | 57 | 0.6 | 0.1 | 4 |
| 5.5 ms | f_obsnoise | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 77 |
| 5.5 ms | f_obsnoise | 100 | 10 | sac:residual_jpf@200x50/seed0 | 8.54 | 18.12 | 0 | [0, 0] | 15 % | 43 % | 29 % | 50 % | 21 % | 56 | 0.6 | 0.1 | 91 |
| 5.5 ms | f_obsnoise | 100 | 10 | base:residual_jpf@200x50/seed0 | 8.98 | 23.05 | 3 | [0, 8] | 15 % | 40 % | 27 % | 73 % | 0 % | 56 | 0.6 | 0.1 | 72 |
| 5.5 ms | f_obsnoise | 100 | 10 | sac:pure@200x50/seed0 | 49.14 | 75.59 | 0 | [0, 0] | 4 % | 16 % | 9 % | 91 % | 0 % | nan | nan | 0.1 | 98 |
| 5.5 ms | f_obsnoise | 100 | 10 | base:pure@200x50/seed0 | 74.66 | 95.30 | 0 | [0, 0] | 4 % | 14 % | 4 % | 96 % | 0 % | nan | nan | 0.1 | 284 |
| 5.5 ms | f_obsnoise | 200 | 50 | lead | 2.33 | 4.18 | 6 | [2, 12] | 3 % | 77 % | 7 % | 93 % | 0 % | 67 | 0.6 | 0.1 | 3 |
| 5.5 ms | f_obsnoise | 200 | 50 | jpf | 1.25 | 3.53 | 45 | [34, 58] | 24 % | 69 % | 36 % | 64 % | 0 % | 62 | 0.6 | 0.1 | 3 |
| 5.5 ms | f_obsnoise | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 214 |
| 5.5 ms | f_obsnoise | 200 | 50 | sac:residual_jpf@200x50/seed0 | 1.64 | 4.32 | 42 | [30, 55] | 17 % | 66 % | 22 % | 43 % | 35 % | 63 | 0.6 | 0.1 | 358 |
| 5.5 ms | f_obsnoise | 200 | 50 | base:residual_jpf@200x50/seed0 | 1.70 | 4.52 | 41 | [30, 53] | 24 % | 70 % | 24 % | 76 % | 0 % | 63 | 0.6 | 0.1 | 420 |
| 5.5 ms | f_obsnoise | 200 | 50 | sac:pure@200x50/seed0 | 14.81 | 28.91 | 2 | [0, 5] | 4 % | 17 % | 14 % | 86 % | 0 % | nan | nan | 0.1 | 436 |
| 5.5 ms | f_obsnoise | 200 | 50 | base:pure@200x50/seed0 | 51.25 | 77.42 | 2 | [0, 5] | 2 % | 8 % | 9 % | 91 % | 0 % | nan | nan | 0.1 | 550 |
| 5.5 ms | f_obsnoise | 300 | 25 | lead | 4.48 | 7.56 | 3 | [0, 8] | 2 % | 25 % | 13 % | 87 % | 0 % | 51 | 0.6 | 0.1 | 20 |
| 5.5 ms | f_obsnoise | 300 | 25 | jpf | 5.06 | 9.34 | 3 | [0, 8] | 7 % | 28 % | 14 % | 86 % | 0 % | 48 | 0.6 | 0.1 | 10 |
| 5.5 ms | f_obsnoise | 300 | 25 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 720 |
| 5.5 ms | f_obsnoise | 300 | 25 | sac:residual_jpf@200x50/seed0 | 2.09 | 5.77 | 16 | [8, 25] | 8 % | 50 % | 17 % | 61 % | 23 % | 68 | 0.6 | 0.1 | 1252 |
| 5.5 ms | f_obsnoise | 300 | 25 | base:residual_jpf@200x50/seed0 | 1.37 | 2.94 | 36 | [25, 48] | 14 % | 40 % | 24 % | 76 % | 0 % | 67 | 0.6 | 0.1 | 1307 |
| 5.5 ms | f_obsnoise | 300 | 25 | sac:pure@200x50/seed0 | 18.40 | 35.79 | 0 | [0, 0] | 2 % | 10 % | 12 % | 88 % | 0 % | nan | nan | 0.1 | 1359 |
| 5.5 ms | f_obsnoise | 300 | 25 | base:pure@200x50/seed0 | 50.75 | 82.20 | 0 | [0, 0] | 1 % | 5 % | 8 % | 92 % | 0 % | nan | nan | 0.1 | 1021 |


### f_net

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | f_net | 100 | 10 | lead | 20.41 | 42.79 | 0 | [0, 0] | 4 % | 25 % | 16 % | 84 % | 0 % | 83 | 15.4 | 8.5 | 10008 |
| 5.5 ms | f_net | 100 | 10 | jpf | 19.57 | 43.89 | 0 | [0, 0] | 6 % | 22 % | 20 % | 80 % | 0 % | 74 | 15.5 | 8.5 | 10030 |
| 5.5 ms | f_net | 100 | 10 | **oracle** | 0.51 | 1.96 | 75 | [64, 84] | 4 % | 19 % | 62 % | 38 % | 0 % | nan | nan | 8.6 | 10187 |
| 5.5 ms | f_net | 100 | 10 | sac:residual_jpf@200x50/seed0 | 18.72 | 36.14 | 0 | [0, 0] | 7 % | 24 % | 24 % | 53 % | 23 % | 75 | 15.5 | 8.5 | 10163 |
| 5.5 ms | f_net | 100 | 10 | base:residual_jpf@200x50/seed0 | 18.62 | 37.47 | 0 | [0, 0] | 6 % | 22 % | 20 % | 80 % | 0 % | 74 | 15.6 | 8.6 | 10179 |
| 5.5 ms | f_net | 100 | 10 | sac:pure@200x50/seed0 | 49.17 | 75.94 | 0 | [0, 0] | 4 % | 16 % | 9 % | 91 % | 0 % | nan | nan | 8.4 | 10108 |
| 5.5 ms | f_net | 100 | 10 | base:pure@200x50/seed0 | 72.30 | 93.91 | 0 | [0, 0] | 4 % | 14 % | 5 % | 95 % | 0 % | nan | nan | 9.2 | 8382 |
| 5.5 ms | f_net | 200 | 50 | lead | 2.85 | 6.33 | 11 | [5, 19] | 4 % | 60 % | 11 % | 89 % | 0 % | 76 | 10.1 | 5.7 | 14314 |
| 5.5 ms | f_net | 200 | 50 | jpf | 1.96 | 4.16 | 22 | [12, 31] | 15 % | 52 % | 25 % | 75 % | 0 % | 72 | 10.1 | 5.7 | 14330 |
| 5.5 ms | f_net | 200 | 50 | **oracle** | 0.01 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 100 % | 0 % | nan | nan | 5.7 | 14827 |
| 5.5 ms | f_net | 200 | 50 | sac:residual_jpf@200x50/seed0 | 2.83 | 6.66 | 20 | [11, 30] | 10 % | 48 % | 24 % | 42 % | 34 % | 73 | 10.1 | 5.6 | 14874 |
| 5.5 ms | f_net | 200 | 50 | base:residual_jpf@200x50/seed0 | 1.77 | 4.82 | 34 | [23, 47] | 11 % | 41 % | 27 % | 73 % | 0 % | 72 | 10.1 | 5.7 | 14900 |
| 5.5 ms | f_net | 200 | 50 | sac:pure@200x50/seed0 | 10.82 | 25.13 | 6 | [2, 12] | 3 % | 20 % | 15 % | 85 % | 0 % | nan | nan | 5.6 | 14912 |
| 5.5 ms | f_net | 200 | 50 | base:pure@200x50/seed0 | 40.77 | 76.28 | 3 | [0, 8] | 2 % | 7 % | 11 % | 89 % | 0 % | nan | nan | 6.1 | 11519 |
| 5.5 ms | f_net | 300 | 25 | lead | 6.97 | 12.01 | 0 | [0, 0] | 2 % | 22 % | 14 % | 86 % | 0 % | 93 | 20.6 | 11.1 | 34350 |
| 5.5 ms | f_net | 300 | 25 | jpf | 7.15 | 12.57 | 2 | [0, 5] | 3 % | 18 % | 16 % | 84 % | 0 % | 90 | 20.7 | 11.1 | 34340 |
| 5.5 ms | f_net | 300 | 25 | **oracle** | 0.61 | 1.11 | 84 | [75, 92] | 3 % | 6 % | 9 % | 91 % | 0 % | nan | nan | 11.1 | 34547 |
| 5.5 ms | f_net | 300 | 25 | sac:residual_jpf@200x50/seed0 | 9.09 | 17.13 | 0 | [0, 0] | 4 % | 17 % | 19 % | 51 % | 30 % | 90 | 20.5 | 11.0 | 34546 |
| 5.5 ms | f_net | 300 | 25 | base:residual_jpf@200x50/seed0 | 6.85 | 12.47 | 0 | [0, 0] | 4 % | 19 % | 15 % | 85 % | 0 % | 90 | 20.6 | 11.0 | 34622 |
| 5.5 ms | f_net | 300 | 25 | sac:pure@200x50/seed0 | 28.39 | 56.20 | 0 | [0, 0] | 1 % | 7 % | 10 % | 90 % | 0 % | nan | nan | 11.1 | 34701 |
| 5.5 ms | f_net | 300 | 25 | base:pure@200x50/seed0 | 55.41 | 85.59 | 0 | [0, 0] | 1 % | 5 % | 6 % | 94 % | 0 % | nan | nan | 11.8 | 30419 |


### f_spikes

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | f_spikes | 100 | 10 | lead | 9.44 | 19.31 | 0 | [0, 0] | 8 % | 46 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | f_spikes | 100 | 10 | jpf | 9.05 | 18.54 | 3 | [0, 8] | 15 % | 39 % | 29 % | 71 % | 0 % | 56 | 0.6 | 0.1 | 0 |
| 5.5 ms | f_spikes | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 224 |
| 5.5 ms | f_spikes | 100 | 10 | sac:residual_jpf@200x50/seed0 | 5.53 | 13.09 | 3 | [0, 8] | 15 % | 47 % | 33 % | 43 % | 24 % | 57 | 0.6 | 0.1 | 274 |
| 5.5 ms | f_spikes | 100 | 10 | base:residual_jpf@200x50/seed0 | 10.91 | 28.61 | 2 | [0, 5] | 11 % | 38 % | 24 % | 76 % | 0 % | 56 | 0.6 | 0.1 | 276 |
| 5.5 ms | f_spikes | 100 | 10 | sac:pure@200x50/seed0 | 21.04 | 53.57 | 0 | [0, 0] | 5 % | 24 % | 19 % | 81 % | 0 % | nan | nan | 0.1 | 291 |
| 5.5 ms | f_spikes | 100 | 10 | base:pure@200x50/seed0 | 67.88 | 90.79 | 0 | [0, 0] | 4 % | 14 % | 7 % | 93 % | 0 % | nan | nan | 0.1 | 610 |
| 5.5 ms | f_spikes | 200 | 50 | lead | 1.85 | 3.32 | 25 | [16, 36] | 4 % | 85 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | f_spikes | 200 | 50 | jpf | 0.96 | 2.98 | 61 | [48, 73] | 35 % | 79 % | 38 % | 62 % | 0 % | 61 | 0.6 | 0.1 | 0 |
| 5.5 ms | f_spikes | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 658 |
| 5.5 ms | f_spikes | 200 | 50 | sac:residual_jpf@200x50/seed0 | 0.80 | 2.63 | 69 | [58, 80] | 10 % | 62 % | 31 % | 28 % | 42 % | 61 | 0.6 | 0.1 | 840 |
| 5.5 ms | f_spikes | 200 | 50 | base:residual_jpf@200x50/seed0 | 1.02 | 2.98 | 55 | [42, 67] | 28 % | 69 % | 34 % | 66 % | 0 % | 61 | 0.6 | 0.1 | 831 |
| 5.5 ms | f_spikes | 200 | 50 | sac:pure@200x50/seed0 | 1.59 | 3.65 | 27 | [16, 38] | 9 % | 78 % | 18 % | 82 % | 0 % | nan | nan | 0.1 | 829 |
| 5.5 ms | f_spikes | 200 | 50 | base:pure@200x50/seed0 | 40.09 | 67.88 | 3 | [0, 8] | 2 % | 9 % | 15 % | 85 % | 0 % | nan | nan | 0.1 | 1261 |
| 5.5 ms | f_spikes | 300 | 25 | lead | 1.43 | 2.75 | 30 | [19, 41] | 7 % | 79 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 6 |
| 5.5 ms | f_spikes | 300 | 25 | jpf | 1.22 | 3.35 | 50 | [38, 62] | 11 % | 59 % | 19 % | 81 % | 0 % | 62 | 0.6 | 0.1 | 6 |
| 5.5 ms | f_spikes | 300 | 25 | **oracle** | 0.01 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 100 % | 0 % | nan | nan | 0.1 | 1687 |
| 5.5 ms | f_spikes | 300 | 25 | sac:residual_jpf@200x50/seed0 | 1.06 | 3.12 | 64 | [53, 75] | 9 % | 60 % | 21 % | 53 % | 26 % | 63 | 0.6 | 0.1 | 2194 |
| 5.5 ms | f_spikes | 300 | 25 | base:residual_jpf@200x50/seed0 | 0.76 | 2.32 | 70 | [58, 81] | 17 % | 62 % | 36 % | 64 % | 0 % | 63 | 0.6 | 0.1 | 2342 |
| 5.5 ms | f_spikes | 300 | 25 | sac:pure@200x50/seed0 | 2.57 | 8.13 | 16 | [8, 25] | 4 % | 40 % | 19 % | 81 % | 0 % | nan | nan | 0.1 | 2310 |
| 5.5 ms | f_spikes | 300 | 25 | base:pure@200x50/seed0 | 41.16 | 73.83 | 5 | [0, 9] | 1 % | 5 % | 13 % | 87 % | 0 % | nan | nan | 0.1 | 2130 |


### realistic

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | realistic | 100 | 10 | lead | 12.21 | 29.95 | 0 | [0, 0] | 7 % | 39 % | 19 % | 81 % | 0 % | 71 | 5.5 | 4.8 | 2311 |
| 5.5 ms | realistic | 100 | 10 | jpf | 12.41 | 31.49 | 2 | [0, 5] | 12 % | 37 % | 23 % | 77 % | 0 % | 61 | 5.5 | 4.8 | 2305 |
| 5.5 ms | realistic | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 3.6 | 2610 |
| 5.5 ms | realistic | 100 | 10 | sac:residual_jpf@200x50/seed0 | 10.64 | 21.14 | 3 | [0, 8] | 12 % | 38 % | 30 % | 51 % | 20 % | 61 | 4.7 | 3.6 | 2614 |
| 5.5 ms | realistic | 100 | 10 | base:residual_jpf@200x50/seed0 | 11.87 | 28.04 | 0 | [0, 0] | 11 % | 37 % | 25 % | 75 % | 0 % | 62 | 4.7 | 3.7 | 2649 |
| 5.5 ms | realistic | 100 | 10 | sac:pure@200x50/seed0 | 31.60 | 57.33 | 0 | [0, 0] | 5 % | 19 % | 14 % | 86 % | 0 % | nan | nan | 3.6 | 2640 |
| 5.5 ms | realistic | 100 | 10 | base:pure@200x50/seed0 | 68.76 | 90.55 | 0 | [0, 0] | 4 % | 15 % | 6 % | 94 % | 0 % | nan | nan | 3.2 | 2822 |
| 5.5 ms | realistic | 200 | 50 | lead | 3.26 | 6.95 | 8 | [2, 16] | 4 % | 59 % | 9 % | 91 % | 0 % | 73 | 6.5 | 5.9 | 5659 |
| 5.5 ms | realistic | 200 | 50 | jpf | 2.24 | 6.09 | 28 | [17, 41] | 18 % | 60 % | 22 % | 78 % | 0 % | 67 | 6.4 | 5.8 | 5648 |
| 5.5 ms | realistic | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 4.3 | 5931 |
| 5.5 ms | realistic | 200 | 50 | sac:residual_jpf@200x50/seed0 | 2.73 | 6.66 | 12 | [5, 22] | 13 % | 54 % | 21 % | 44 % | 35 % | 68 | 5.3 | 4.3 | 5960 |
| 5.5 ms | realistic | 200 | 50 | base:residual_jpf@200x50/seed0 | 2.66 | 6.45 | 25 | [14, 36] | 16 % | 59 % | 20 % | 80 % | 0 % | 68 | 5.3 | 4.3 | 5984 |
| 5.5 ms | realistic | 200 | 50 | sac:pure@200x50/seed0 | 19.24 | 37.67 | 0 | [0, 0] | 3 % | 15 % | 11 % | 89 % | 0 % | nan | nan | 4.4 | 5940 |
| 5.5 ms | realistic | 200 | 50 | base:pure@200x50/seed0 | 54.43 | 81.52 | 0 | [0, 0] | 2 % | 7 % | 8 % | 92 % | 0 % | nan | nan | 4.3 | 5959 |
| 5.5 ms | realistic | 300 | 25 | lead | 1.55 | 4.05 | 31 | [20, 42] | 3 % | 66 % | 10 % | 90 % | 0 % | 68 | 2.9 | 2.4 | 611 |
| 5.5 ms | realistic | 300 | 25 | jpf | 1.10 | 2.75 | 52 | [39, 64] | 14 % | 61 % | 31 % | 69 % | 0 % | 65 | 2.9 | 2.4 | 619 |
| 5.5 ms | realistic | 300 | 25 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 2.1 | 2105 |
| 5.5 ms | realistic | 300 | 25 | sac:residual_jpf@200x50/seed0 | 1.07 | 2.56 | 56 | [44, 67] | 10 % | 53 % | 25 % | 44 % | 31 % | 65 | 2.5 | 2.1 | 2519 |
| 5.5 ms | realistic | 300 | 25 | base:residual_jpf@200x50/seed0 | 1.36 | 3.40 | 47 | [36, 59] | 14 % | 67 % | 21 % | 79 % | 0 % | 65 | 2.5 | 2.1 | 2917 |
| 5.5 ms | realistic | 300 | 25 | sac:pure@200x50/seed0 | 2.70 | 9.54 | 16 | [8, 25] | 3 % | 38 % | 19 % | 81 % | 0 % | nan | nan | 2.0 | 2837 |
| 5.5 ms | realistic | 300 | 25 | base:pure@200x50/seed0 | 36.50 | 65.93 | 5 | [0, 11] | 1 % | 6 % | 17 % | 83 % | 0 % | nan | nan | 1.5 | 4640 |
