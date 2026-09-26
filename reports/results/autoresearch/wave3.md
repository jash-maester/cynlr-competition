# Evaluation `wave3` (2026-09-26)

Methods: jpf, sac:runs/blend_jpf_sa_dr2_pmix_smix_seed2_f03781, sac:runs/residual_jpf_sa_dr2_pmix_smix_seed1_7afb92,runs/residual_jpf_sa_dr2_pmix_smix_seed2_8fb207, sac:runs/pure_dr2_pmix_smix_seed1_42e891, sac:runs/blend_jpf_dr2_pmix_smix_seed3_469b5c · profiles: s_nominal, s_relaxed, s_heavy, s_extreme, f_rxslow, realistic · cells (speed, size): (200, 50), (300, 25), (100, 10) · 64 paths per cell · eval seed 100000 (+ cell index; common random numbers per cell) · command clock 5.5 ms · checkpoint `latest.pt` · 1706 s on 6 worker(s).

Metric: the app's Error % per path (flagged UI ticks / ticks, the twin's own counter); pass = Error % < 1 %; 95 % CI = percentile bootstrap over paths.  Classical names run through the classical grid evaluator (client-side in-flight guard, as `reports/classical.md`); `env:`, `oracle`, `sac:` and `base:` rows run inside `ChaseEnv` (one command per clock slot unless ChaseEnv's client-side in-flight guard (AckGuard, max_inflight 1, min_send 5 ms; the controller's own in-flight count when it has one) withholds it — `skip` = withheld slots); `base:` = the SAC run's base controller alone in that env (a = 0); SAC labels are `sac:<tag>@<train speed>x<train size>/seed<k>`.  Error budget columns as in `reports/classical.md`: `junction ±5` / `transient ±20` = share of flagged ticks near a path boundary; misses split into `timing` / `forecast` / `dither/clip`; `H` = forecast horizon, `d̂` / `d` = estimated / true send→apply delay (ms), `skip` = sends withheld by the guard.

## Headline

Profile **s_nominal**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:blend_jpf_sa_dr2@200x50 | sac:residual_jpf_sa_dr2@200x50 | sac:pure_dr2@200x50 | sac:blend_jpf_dr2@200x50 |
|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 9.05 (3) | 6.36 (3) | 7.90 ± 0.01 (1 ± 1) [2 seeds] | 8.96 (3) | 8.30 (2) |
| 200 | 50 | **jpf** 0.96 (61) | 0.84 (56) | 0.95 ± 0.03 (57 ± 4) [2 seeds] | 1.40 (27) | 0.87 (64) |
| 300 | 25 | **jpf** 1.22 (50) | 0.69 (75) | 0.62 ± 0.01 (80 ± 2) [2 seeds] | 1.21 (42) | 1.23 (45) |

Profile **s_relaxed**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:blend_jpf_sa_dr2@200x50 | sac:residual_jpf_sa_dr2@200x50 | sac:pure_dr2@200x50 | sac:blend_jpf_dr2@200x50 |
|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 10.67 (2) | 9.90 (0) | 12.47 ± 2.23 (0 ± 0) [2 seeds] | 9.65 (3) | 9.71 (2) |
| 200 | 50 | **jpf** 2.35 (30) | 1.58 (47) | 1.32 ± 0.10 (52 ± 9) [2 seeds] | 1.50 (28) | 1.72 (34) |
| 300 | 25 | **jpf** 1.68 (34) | 1.22 (42) | 1.06 ± 0.04 (56 ± 8) [2 seeds] | 1.47 (28) | 1.49 (45) |

Profile **s_heavy**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:blend_jpf_sa_dr2@200x50 | sac:residual_jpf_sa_dr2@200x50 | sac:pure_dr2@200x50 | sac:blend_jpf_dr2@200x50 |
|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 12.33 (0) | 11.87 (0) | 11.24 ± 0.24 (0 ± 0) [2 seeds] | 10.42 (2) | 10.57 (3) |
| 200 | 50 | **jpf** 2.63 (17) | 1.97 (34) | 2.13 ± 0.18 (34 ± 0) [2 seeds] | 1.72 (27) | 2.97 (6) |
| 300 | 25 | **jpf** 2.33 (19) | 1.59 (31) | 1.58 ± 0.03 (35 ± 4) [2 seeds] | 1.52 (23) | 2.71 (16) |

Profile **s_extreme**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:blend_jpf_sa_dr2@200x50 | sac:residual_jpf_sa_dr2@200x50 | sac:pure_dr2@200x50 | sac:blend_jpf_dr2@200x50 |
|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 14.01 (0) | 17.22 (0) | 18.40 ± 0.39 (0 ± 0) [2 seeds] | 14.59 (2) | 17.36 (0) |
| 200 | 50 | **jpf** 5.46 (3) | 5.24 (5) | 6.20 ± 0.08 (2 ± 1) [2 seeds] | 2.97 (11) | 5.50 (3) |
| 300 | 25 | **jpf** 5.18 (8) | 5.33 (8) | 5.58 ± 0.25 (3 ± 2) [2 seeds] | 3.64 (9) | 4.77 (6) |

Profile **f_rxslow**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:blend_jpf_sa_dr2@200x50 | sac:residual_jpf_sa_dr2@200x50 | sac:pure_dr2@200x50 | sac:blend_jpf_dr2@200x50 |
|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 9.20 (3) | 9.10 (0) | 9.85 ± 0.12 (1 ± 1) [2 seeds] | 11.01 (0) | 8.85 (5) |
| 200 | 50 | **jpf** 1.17 (55) | 1.20 (36) | 1.20 ± 0.03 (45 ± 2) [2 seeds] | 1.66 (27) | 1.18 (44) |
| 300 | 25 | **jpf** 0.92 (62) | 1.01 (58) | 0.90 ± 0.01 (62 ± 3) [2 seeds] | 1.57 (33) | 1.04 (56) |

Profile **realistic**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:blend_jpf_sa_dr2@200x50 | sac:residual_jpf_sa_dr2@200x50 | sac:pure_dr2@200x50 | sac:blend_jpf_dr2@200x50 |
|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 12.41 (2) | 10.15 (2) | 11.33 ± 0.39 (2 ± 0) [2 seeds] | 11.46 (3) | 9.28 (6) |
| 200 | 50 | **jpf** 2.24 (28) | 2.62 (16) | 3.40 ± 0.30 (9 ± 2) [2 seeds] | 8.31 (2) | 2.92 (9) |
| 300 | 25 | **jpf** 1.10 (52) | 0.90 (66) | 0.88 ± 0.21 (69 ± 11) [2 seeds] | 1.14 (45) | 1.13 (48) |


## Paired differences

Baseline: **jpf** (paired over path index; negative Δ mean / positive Δ pass = better).

| profile | speed | size | method | n | Δ mean % [95 % CI] | Δ pass % [95 % CI] | win % |
|---|---|---|---|---|---|---|---|
| s_nominal | 100 | 10 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | -2.69 [-3.84, -1.66] | +0 [-5, +5] | 69 |
| s_nominal | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | -1.14 [-2.27, -0.14] | -3 [-8, +0] | 59 |
| s_nominal | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | -1.15 [-2.25, -0.13] | -2 [-8, +3] | 59 |
| s_nominal | 100 | 10 | sac:pure_dr2@200x50/seed1 | 64 | -0.09 [-1.21, +0.98] | +0 [-5, +5] | 48 |
| s_nominal | 100 | 10 | sac:blend_jpf_dr2@200x50/seed3 | 64 | -0.75 [-2.01, +0.66] | -2 [-8, +3] | 58 |
| s_relaxed | 100 | 10 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | -0.77 [-2.45, +0.81] | -2 [-5, +0] | 50 |
| s_relaxed | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | +4.04 [+2.37, +5.70] | -2 [-5, +0] | 25 |
| s_relaxed | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | -0.43 [-2.16, +1.32] | -2 [-5, +0] | 53 |
| s_relaxed | 100 | 10 | sac:pure_dr2@200x50/seed1 | 64 | -1.02 [-2.39, +0.40] | +2 [-3, +8] | 53 |
| s_relaxed | 100 | 10 | sac:blend_jpf_dr2@200x50/seed3 | 64 | -0.96 [-2.43, +0.61] | +0 [-5, +5] | 56 |
| s_heavy | 100 | 10 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | -0.46 [-1.75, +0.83] | +0 [+0, +0] | 47 |
| s_heavy | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | -0.84 [-2.37, +0.70] | +0 [+0, +0] | 59 |
| s_heavy | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | -1.33 [-2.67, +0.06] | +0 [+0, +0] | 59 |
| s_heavy | 100 | 10 | sac:pure_dr2@200x50/seed1 | 64 | -1.91 [-3.37, -0.48] | +2 [+0, +5] | 61 |
| s_heavy | 100 | 10 | sac:blend_jpf_dr2@200x50/seed3 | 64 | -1.76 [-3.43, -0.02] | +3 [+0, +8] | 59 |
| s_extreme | 100 | 10 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | +3.21 [+1.30, +5.04] | +0 [+0, +0] | 36 |
| s_extreme | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | +4.00 [+2.01, +5.98] | +0 [+0, +0] | 30 |
| s_extreme | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | +4.77 [+2.60, +7.05] | +0 [+0, +0] | 33 |
| s_extreme | 100 | 10 | sac:pure_dr2@200x50/seed1 | 64 | +0.58 [-0.91, +2.18] | +2 [+0, +5] | 48 |
| s_extreme | 100 | 10 | sac:blend_jpf_dr2@200x50/seed3 | 64 | +3.35 [+1.49, +5.20] | +0 [+0, +0] | 36 |
| f_rxslow | 100 | 10 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | -0.10 [-1.20, +0.98] | -3 [-8, +0] | 48 |
| f_rxslow | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | +0.78 [-0.53, +2.09] | -3 [-8, +0] | 33 |
| f_rxslow | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | +0.53 [-0.59, +1.64] | -2 [-8, +3] | 45 |
| f_rxslow | 100 | 10 | sac:pure_dr2@200x50/seed1 | 64 | +1.81 [+0.54, +3.11] | -3 [-8, +0] | 41 |
| f_rxslow | 100 | 10 | sac:blend_jpf_dr2@200x50/seed3 | 64 | -0.35 [-1.55, +0.80] | +2 [-5, +8] | 48 |
| realistic | 100 | 10 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | -2.26 [-3.74, -0.84] | +0 [+0, +0] | 59 |
| realistic | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | -0.69 [-1.95, +0.59] | +0 [-5, +5] | 52 |
| realistic | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | -1.46 [-2.97, -0.05] | +0 [+0, +0] | 55 |
| realistic | 100 | 10 | sac:pure_dr2@200x50/seed1 | 64 | -0.95 [-2.67, +0.71] | +2 [+0, +5] | 52 |
| realistic | 100 | 10 | sac:blend_jpf_dr2@200x50/seed3 | 64 | -3.12 [-4.43, -1.87] | +5 [+0, +11] | 70 |
| s_nominal | 200 | 50 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | -0.12 [-0.42, +0.16] | -5 [-19, +11] | 41 |
| s_nominal | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | +0.02 [-0.28, +0.32] | -8 [-23, +8] | 41 |
| s_nominal | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | -0.04 [-0.37, +0.25] | +0 [-12, +14] | 38 |
| s_nominal | 200 | 50 | sac:pure_dr2@200x50/seed1 | 64 | +0.43 [+0.14, +0.73] | -34 [-50, -19] | 27 |
| s_nominal | 200 | 50 | sac:blend_jpf_dr2@200x50/seed3 | 64 | -0.09 [-0.40, +0.18] | +3 [-12, +19] | 41 |
| s_relaxed | 200 | 50 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | -0.77 [-1.43, -0.14] | +17 [+2, +33] | 61 |
| s_relaxed | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | -1.13 [-1.70, -0.57] | +31 [+17, +45] | 69 |
| s_relaxed | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | -0.93 [-1.53, -0.40] | +14 [+2, +27] | 64 |
| s_relaxed | 200 | 50 | sac:pure_dr2@200x50/seed1 | 64 | -0.85 [-1.39, -0.33] | -2 [-16, +12] | 56 |
| s_relaxed | 200 | 50 | sac:blend_jpf_dr2@200x50/seed3 | 64 | -0.63 [-1.24, -0.02] | +5 [-12, +20] | 58 |
| s_heavy | 200 | 50 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | -0.66 [-1.19, -0.16] | +17 [+3, +31] | 56 |
| s_heavy | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | -0.68 [-1.39, +0.01] | +17 [+5, +30] | 61 |
| s_heavy | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | -0.32 [-1.10, +0.49] | +17 [+5, +31] | 53 |
| s_heavy | 200 | 50 | sac:pure_dr2@200x50/seed1 | 64 | -0.91 [-1.46, -0.40] | +9 [-5, +23] | 66 |
| s_heavy | 200 | 50 | sac:blend_jpf_dr2@200x50/seed3 | 64 | +0.34 [-0.26, +0.90] | -11 [-20, -3] | 34 |
| s_extreme | 200 | 50 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | -0.22 [-1.06, +0.65] | +2 [-3, +6] | 45 |
| s_extreme | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | +0.65 [-0.35, +1.66] | -2 [-8, +3] | 39 |
| s_extreme | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | +0.82 [-0.03, +1.72] | +0 [-5, +5] | 39 |
| s_extreme | 200 | 50 | sac:pure_dr2@200x50/seed1 | 64 | -2.49 [-3.23, -1.74] | +8 [-2, +16] | 77 |
| s_extreme | 200 | 50 | sac:blend_jpf_dr2@200x50/seed3 | 64 | +0.04 [-0.85, +0.93] | +0 [-5, +5] | 47 |
| f_rxslow | 200 | 50 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | +0.03 [-0.36, +0.37] | -19 [-33, -5] | 38 |
| f_rxslow | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | +0.01 [-0.30, +0.30] | -12 [-28, +3] | 38 |
| f_rxslow | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | +0.06 [-0.27, +0.38] | -8 [-22, +6] | 28 |
| f_rxslow | 200 | 50 | sac:pure_dr2@200x50/seed1 | 64 | +0.49 [+0.16, +0.82] | -28 [-44, -12] | 30 |
| f_rxslow | 200 | 50 | sac:blend_jpf_dr2@200x50/seed3 | 64 | +0.02 [-0.33, +0.34] | -11 [-27, +5] | 31 |
| realistic | 200 | 50 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | +0.38 [-0.15, +0.87] | -12 [-23, -2] | 33 |
| realistic | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | +1.46 [+0.88, +2.08] | -20 [-31, -9] | 25 |
| realistic | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | +0.85 [+0.33, +1.34] | -17 [-28, -6] | 27 |
| realistic | 200 | 50 | sac:pure_dr2@200x50/seed1 | 64 | +6.07 [+5.12, +7.07] | -27 [-38, -16] | 3 |
| realistic | 200 | 50 | sac:blend_jpf_dr2@200x50/seed3 | 64 | +0.68 [+0.19, +1.16] | -19 [-30, -9] | 28 |
| s_nominal | 300 | 25 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | -0.53 [-0.83, -0.25] | +25 [+11, +41] | 64 |
| s_nominal | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | -0.61 [-0.92, -0.33] | +33 [+20, +45] | 67 |
| s_nominal | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | -0.59 [-0.88, -0.32] | +28 [+14, +42] | 66 |
| s_nominal | 300 | 25 | sac:pure_dr2@200x50/seed1 | 64 | -0.01 [-0.27, +0.24] | -8 [-22, +6] | 39 |
| s_nominal | 300 | 25 | sac:blend_jpf_dr2@200x50/seed3 | 64 | +0.01 [-0.25, +0.30] | -5 [-17, +8] | 44 |
| s_relaxed | 300 | 25 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | -0.46 [-0.81, -0.13] | +8 [-8, +22] | 56 |
| s_relaxed | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | -0.58 [-0.92, -0.26] | +14 [+0, +28] | 61 |
| s_relaxed | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | -0.66 [-1.00, -0.34] | +30 [+16, +45] | 66 |
| s_relaxed | 300 | 25 | sac:pure_dr2@200x50/seed1 | 64 | -0.21 [-0.56, +0.14] | -6 [-22, +9] | 45 |
| s_relaxed | 300 | 25 | sac:blend_jpf_dr2@200x50/seed3 | 64 | -0.19 [-0.49, +0.09] | +11 [-3, +25] | 53 |
| s_heavy | 300 | 25 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | -0.74 [-1.16, -0.32] | +12 [+0, +25] | 70 |
| s_heavy | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | -0.72 [-1.20, -0.27] | +12 [+2, +23] | 58 |
| s_heavy | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | -0.77 [-1.29, -0.29] | +20 [+8, +33] | 59 |
| s_heavy | 300 | 25 | sac:pure_dr2@200x50/seed1 | 64 | -0.81 [-1.18, -0.44] | +5 [-6, +16] | 62 |
| s_heavy | 300 | 25 | sac:blend_jpf_dr2@200x50/seed3 | 64 | +0.38 [-0.06, +0.84] | -3 [-12, +6] | 42 |
| s_extreme | 300 | 25 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | +0.15 [-0.67, +1.04] | +0 [-6, +6] | 44 |
| s_extreme | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | +0.65 [-0.17, +1.51] | -6 [-12, -2] | 41 |
| s_extreme | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | +0.15 [-0.64, +0.98] | -3 [-11, +5] | 42 |
| s_extreme | 300 | 25 | sac:pure_dr2@200x50/seed1 | 64 | -1.54 [-2.22, -0.88] | +2 [-5, +8] | 62 |
| s_extreme | 300 | 25 | sac:blend_jpf_dr2@200x50/seed3 | 64 | -0.41 [-1.20, +0.38] | -2 [-5, +0] | 47 |
| f_rxslow | 300 | 25 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | +0.09 [-0.17, +0.32] | -5 [-19, +11] | 41 |
| f_rxslow | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | -0.03 [-0.25, +0.17] | +3 [-9, +16] | 34 |
| f_rxslow | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | -0.02 [-0.25, +0.21] | -3 [-19, +12] | 45 |
| f_rxslow | 300 | 25 | sac:pure_dr2@200x50/seed1 | 64 | +0.65 [+0.31, +1.00] | -30 [-45, -12] | 30 |
| f_rxslow | 300 | 25 | sac:blend_jpf_dr2@200x50/seed3 | 64 | +0.11 [-0.17, +0.38] | -6 [-20, +9] | 38 |
| realistic | 300 | 25 | sac:blend_jpf_sa_dr2@200x50/seed2 | 64 | -0.19 [-0.48, +0.07] | +14 [+0, +28] | 55 |
| realistic | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed1 | 64 | -0.43 [-0.69, -0.19] | +28 [+14, +41] | 61 |
| realistic | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed2 | 64 | -0.01 [-0.33, +0.33] | +6 [-11, +23] | 39 |
| realistic | 300 | 25 | sac:pure_dr2@200x50/seed1 | 64 | +0.04 [-0.23, +0.28] | -6 [-19, +6] | 41 |
| realistic | 300 | 25 | sac:blend_jpf_dr2@200x50/seed3 | 64 | +0.03 [-0.27, +0.30] | -3 [-19, +12] | 42 |


## Full tables


### s_nominal

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | s_nominal | 100 | 10 | jpf | 9.05 | 18.54 | 3 | [0, 8] | 15 % | 39 % | 29 % | 71 % | 0 % | 56 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_nominal | 100 | 10 | **sac:blend_jpf_sa_dr2@200x50/seed2** | 6.36 | 14.70 | 3 | [0, 8] | 14 % | 42 % | 29 % | 51 % | 20 % | 57 | 0.6 | 0.1 | 103 |
| 5.5 ms | s_nominal | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed1 | 7.91 | 15.77 | 0 | [0, 0] | 16 % | 45 % | 26 % | 53 % | 22 % | 56 | 0.6 | 0.1 | 123 |
| 5.5 ms | s_nominal | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed2 | 7.90 | 18.79 | 2 | [0, 5] | 15 % | 44 % | 27 % | 53 % | 20 % | 56 | 0.6 | 0.1 | 125 |
| 5.5 ms | s_nominal | 100 | 10 | sac:pure_dr2@200x50/seed1 | 8.96 | 19.08 | 3 | [0, 8] | 11 % | 49 % | 29 % | 71 % | 0 % | nan | nan | 0.1 | 208 |
| 5.5 ms | s_nominal | 100 | 10 | sac:blend_jpf_dr2@200x50/seed3 | 8.30 | 17.30 | 2 | [0, 5] | 15 % | 48 % | 28 % | 50 % | 22 % | 57 | 0.6 | 0.1 | 107 |
| 5.5 ms | s_nominal | 200 | 50 | jpf | 0.96 | 2.98 | 61 | [48, 73] | 35 % | 79 % | 38 % | 62 % | 0 % | 61 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_nominal | 200 | 50 | **sac:blend_jpf_sa_dr2@200x50/seed2** | 0.84 | 2.17 | 56 | [44, 69] | 16 % | 85 % | 29 % | 23 % | 48 % | 61 | 0.6 | 0.1 | 404 |
| 5.5 ms | s_nominal | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed1 | 0.98 | 2.93 | 53 | [41, 66] | 15 % | 73 % | 30 % | 27 % | 43 % | 61 | 0.6 | 0.1 | 450 |
| 5.5 ms | s_nominal | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed2 | 0.92 | 2.77 | 61 | [48, 73] | 11 % | 75 % | 29 % | 26 % | 45 % | 61 | 0.6 | 0.1 | 462 |
| 5.5 ms | s_nominal | 200 | 50 | sac:pure_dr2@200x50/seed1 | 1.40 | 2.98 | 27 | [16, 38] | 4 % | 90 % | 18 % | 82 % | 0 % | nan | nan | 0.1 | 817 |
| 5.5 ms | s_nominal | 200 | 50 | sac:blend_jpf_dr2@200x50/seed3 | 0.87 | 2.63 | 64 | [52, 75] | 8 % | 69 % | 24 % | 28 % | 47 % | 61 | 0.6 | 0.1 | 599 |
| 5.5 ms | s_nominal | 300 | 25 | jpf | 1.22 | 3.35 | 50 | [38, 62] | 11 % | 59 % | 19 % | 81 % | 0 % | 62 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_nominal | 300 | 25 | sac:blend_jpf_sa_dr2@200x50/seed2 | 0.69 | 1.54 | 75 | [64, 84] | 16 % | 77 % | 24 % | 18 % | 58 % | 63 | 0.6 | 0.1 | 1737 |
| 5.5 ms | s_nominal | 300 | 25 | **sac:residual_jpf_sa_dr2@200x50/seed1** | 0.61 | 1.34 | 83 | [73, 91] | 14 % | 77 % | 33 % | 20 % | 47 % | 63 | 0.6 | 0.1 | 1655 |
| 5.5 ms | s_nominal | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed2 | 0.63 | 1.65 | 78 | [67, 88] | 13 % | 70 % | 32 % | 26 % | 42 % | 63 | 0.6 | 0.1 | 1685 |
| 5.5 ms | s_nominal | 300 | 25 | sac:pure_dr2@200x50/seed1 | 1.21 | 2.42 | 42 | [31, 55] | 10 % | 86 % | 16 % | 84 % | 0 % | nan | nan | 0.1 | 2281 |
| 5.5 ms | s_nominal | 300 | 25 | sac:blend_jpf_dr2@200x50/seed3 | 1.23 | 3.05 | 45 | [33, 58] | 11 % | 65 % | 23 % | 42 % | 35 % | 63 | 0.6 | 0.1 | 1528 |


### s_relaxed

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | s_relaxed | 100 | 10 | jpf | 10.67 | 26.93 | 2 | [0, 5] | 12 % | 37 % | 23 % | 77 % | 0 % | 56 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_relaxed | 100 | 10 | sac:blend_jpf_sa_dr2@200x50/seed2 | 9.90 | 20.22 | 0 | [0, 0] | 11 % | 40 % | 25 % | 57 % | 18 % | 57 | 0.6 | 0.1 | 128 |
| 5.5 ms | s_relaxed | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed1 | 14.71 | 27.84 | 0 | [0, 0] | 6 % | 33 % | 18 % | 64 % | 18 % | 55 | 0.6 | 0.1 | 135 |
| 5.5 ms | s_relaxed | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed2 | 10.24 | 22.80 | 0 | [0, 0] | 10 % | 40 % | 23 % | 54 % | 22 % | 57 | 0.6 | 0.1 | 123 |
| 5.5 ms | s_relaxed | 100 | 10 | **sac:pure_dr2@200x50/seed1** | 9.65 | 18.74 | 3 | [0, 8] | 9 % | 46 % | 26 % | 74 % | 0 % | nan | nan | 0.1 | 237 |
| 5.5 ms | s_relaxed | 100 | 10 | sac:blend_jpf_dr2@200x50/seed3 | 9.71 | 21.71 | 2 | [0, 5] | 11 % | 44 % | 25 % | 56 % | 20 % | 58 | 0.6 | 0.1 | 125 |
| 5.5 ms | s_relaxed | 200 | 50 | jpf | 2.35 | 6.30 | 30 | [19, 41] | 20 % | 57 % | 26 % | 74 % | 0 % | 61 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_relaxed | 200 | 50 | sac:blend_jpf_sa_dr2@200x50/seed2 | 1.58 | 4.46 | 47 | [34, 59] | 13 % | 64 % | 20 % | 37 % | 43 % | 61 | 0.6 | 0.1 | 447 |
| 5.5 ms | s_relaxed | 200 | 50 | **sac:residual_jpf_sa_dr2@200x50/seed1** | 1.22 | 3.70 | 61 | [48, 72] | 12 % | 62 % | 30 % | 28 % | 42 % | 61 | 0.6 | 0.1 | 543 |
| 5.5 ms | s_relaxed | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed2 | 1.42 | 4.22 | 44 | [31, 56] | 17 % | 70 % | 31 % | 32 % | 37 % | 61 | 0.6 | 0.1 | 379 |
| 5.5 ms | s_relaxed | 200 | 50 | sac:pure_dr2@200x50/seed1 | 1.50 | 3.01 | 28 | [17, 39] | 4 % | 83 % | 16 % | 84 % | 0 % | nan | nan | 0.1 | 841 |
| 5.5 ms | s_relaxed | 200 | 50 | sac:blend_jpf_dr2@200x50/seed3 | 1.72 | 3.63 | 34 | [23, 45] | 8 % | 52 % | 18 % | 52 % | 30 % | 61 | 0.6 | 0.1 | 526 |
| 5.5 ms | s_relaxed | 300 | 25 | jpf | 1.68 | 3.99 | 34 | [23, 45] | 12 % | 50 % | 20 % | 80 % | 0 % | 63 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_relaxed | 300 | 25 | sac:blend_jpf_sa_dr2@200x50/seed2 | 1.22 | 3.01 | 42 | [31, 55] | 12 % | 54 % | 22 % | 35 % | 43 % | 63 | 0.6 | 0.1 | 1685 |
| 5.5 ms | s_relaxed | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed1 | 1.10 | 2.64 | 48 | [36, 61] | 10 % | 46 % | 31 % | 32 % | 37 % | 63 | 0.6 | 0.1 | 1848 |
| 5.5 ms | s_relaxed | 300 | 25 | **sac:residual_jpf_sa_dr2@200x50/seed2** | 1.02 | 2.45 | 64 | [52, 75] | 12 % | 59 % | 25 % | 37 % | 38 % | 63 | 0.6 | 0.1 | 1749 |
| 5.5 ms | s_relaxed | 300 | 25 | sac:pure_dr2@200x50/seed1 | 1.47 | 3.27 | 28 | [19, 39] | 6 % | 72 % | 17 % | 83 % | 0 % | nan | nan | 0.1 | 2390 |
| 5.5 ms | s_relaxed | 300 | 25 | sac:blend_jpf_dr2@200x50/seed3 | 1.49 | 3.75 | 45 | [33, 56] | 11 % | 52 % | 23 % | 42 % | 35 % | 63 | 0.6 | 0.1 | 1596 |


### s_heavy

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | s_heavy | 100 | 10 | jpf | 12.33 | 27.52 | 0 | [0, 0] | 10 % | 34 % | 24 % | 76 % | 0 % | 57 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_heavy | 100 | 10 | sac:blend_jpf_sa_dr2@200x50/seed2 | 11.87 | 24.92 | 0 | [0, 0] | 8 % | 38 % | 20 % | 63 % | 16 % | 59 | 0.6 | 0.1 | 119 |
| 5.5 ms | s_heavy | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed1 | 11.48 | 24.11 | 0 | [0, 0] | 12 % | 42 % | 22 % | 57 % | 21 % | 56 | 0.6 | 0.1 | 127 |
| 5.5 ms | s_heavy | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed2 | 11.00 | 22.15 | 0 | [0, 0] | 12 % | 40 % | 23 % | 59 % | 18 % | 58 | 0.6 | 0.1 | 115 |
| 5.5 ms | s_heavy | 100 | 10 | **sac:pure_dr2@200x50/seed1** | 10.42 | 24.71 | 2 | [0, 5] | 11 % | 44 % | 26 % | 74 % | 0 % | nan | nan | 0.1 | 200 |
| 5.5 ms | s_heavy | 100 | 10 | sac:blend_jpf_dr2@200x50/seed3 | 10.57 | 22.10 | 3 | [0, 8] | 9 % | 39 % | 25 % | 56 % | 19 % | 58 | 0.6 | 0.1 | 107 |
| 5.5 ms | s_heavy | 200 | 50 | jpf | 2.63 | 6.16 | 17 | [8, 27] | 11 % | 52 % | 16 % | 84 % | 0 % | 62 | 0.6 | 0.1 | 0 |
| 5.5 ms | s_heavy | 200 | 50 | sac:blend_jpf_sa_dr2@200x50/seed2 | 1.97 | 4.85 | 34 | [23, 47] | 15 % | 55 % | 21 % | 37 % | 42 % | 61 | 0.6 | 0.1 | 395 |
| 5.5 ms | s_heavy | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed1 | 1.95 | 5.85 | 34 | [23, 47] | 15 % | 55 % | 24 % | 43 % | 33 % | 61 | 0.6 | 0.1 | 571 |
| 5.5 ms | s_heavy | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed2 | 2.30 | 7.67 | 34 | [23, 47] | 14 % | 54 % | 23 % | 42 % | 34 % | 61 | 0.6 | 0.1 | 512 |
| 5.5 ms | s_heavy | 200 | 50 | **sac:pure_dr2@200x50/seed1** | 1.72 | 3.99 | 27 | [16, 38] | 4 % | 66 % | 24 % | 76 % | 0 % | nan | nan | 0.1 | 768 |
| 5.5 ms | s_heavy | 200 | 50 | sac:blend_jpf_dr2@200x50/seed3 | 2.97 | 5.18 | 6 | [2, 12] | 4 % | 49 % | 17 % | 66 % | 18 % | 61 | 0.6 | 0.1 | 552 |
| 5.5 ms | s_heavy | 300 | 25 | jpf | 2.33 | 5.99 | 19 | [9, 28] | 11 % | 48 % | 18 % | 82 % | 0 % | 63 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_heavy | 300 | 25 | sac:blend_jpf_sa_dr2@200x50/seed2 | 1.59 | 4.37 | 31 | [20, 42] | 13 % | 53 % | 19 % | 40 % | 42 % | 63 | 0.6 | 0.1 | 1747 |
| 5.5 ms | s_heavy | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed1 | 1.61 | 3.77 | 31 | [20, 44] | 11 % | 46 % | 26 % | 43 % | 31 % | 63 | 0.6 | 0.1 | 1981 |
| 5.5 ms | s_heavy | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed2 | 1.56 | 4.09 | 39 | [28, 52] | 11 % | 54 % | 27 % | 40 % | 33 % | 63 | 0.6 | 0.1 | 1665 |
| 5.5 ms | s_heavy | 300 | 25 | **sac:pure_dr2@200x50/seed1** | 1.52 | 3.07 | 23 | [14, 34] | 7 % | 63 % | 22 % | 78 % | 0 % | nan | nan | 0.1 | 2420 |
| 5.5 ms | s_heavy | 300 | 25 | sac:blend_jpf_dr2@200x50/seed3 | 2.71 | 6.02 | 16 | [8, 25] | 7 % | 43 % | 16 % | 61 % | 23 % | 64 | 0.6 | 0.1 | 1467 |


### s_extreme

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | s_extreme | 100 | 10 | **jpf** | 14.01 | 24.78 | 0 | [0, 0] | 7 % | 31 % | 18 % | 82 % | 0 % | 62 | 0.6 | 0.1 | 1 |
| 5.5 ms | s_extreme | 100 | 10 | sac:blend_jpf_sa_dr2@200x50/seed2 | 17.22 | 31.29 | 0 | [0, 0] | 6 % | 27 % | 17 % | 65 % | 18 % | 61 | 0.6 | 0.1 | 164 |
| 5.5 ms | s_extreme | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed1 | 18.01 | 33.07 | 0 | [0, 0] | 7 % | 29 % | 17 % | 64 % | 19 % | 63 | 0.6 | 0.1 | 155 |
| 5.5 ms | s_extreme | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed2 | 18.78 | 35.30 | 0 | [0, 0] | 8 % | 30 % | 16 % | 63 % | 20 % | 61 | 0.6 | 0.1 | 141 |
| 5.5 ms | s_extreme | 100 | 10 | sac:pure_dr2@200x50/seed1 | 14.59 | 26.51 | 2 | [0, 5] | 7 % | 33 % | 22 % | 78 % | 0 % | nan | nan | 0.1 | 221 |
| 5.5 ms | s_extreme | 100 | 10 | sac:blend_jpf_dr2@200x50/seed3 | 17.36 | 35.12 | 0 | [0, 0] | 7 % | 30 % | 18 % | 66 % | 16 % | 63 | 0.6 | 0.1 | 148 |
| 5.5 ms | s_extreme | 200 | 50 | jpf | 5.46 | 11.15 | 3 | [0, 8] | 3 % | 31 % | 13 % | 87 % | 0 % | 65 | 0.6 | 0.1 | 1 |
| 5.5 ms | s_extreme | 200 | 50 | sac:blend_jpf_sa_dr2@200x50/seed2 | 5.24 | 11.45 | 5 | [0, 11] | 5 % | 34 % | 15 % | 56 % | 29 % | 65 | 0.6 | 0.1 | 590 |
| 5.5 ms | s_extreme | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed1 | 6.11 | 12.16 | 2 | [0, 5] | 5 % | 30 % | 17 % | 56 % | 27 % | 64 | 0.6 | 0.1 | 565 |
| 5.5 ms | s_extreme | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed2 | 6.28 | 13.04 | 3 | [0, 8] | 5 % | 31 % | 15 % | 60 % | 25 % | 66 | 0.6 | 0.1 | 570 |
| 5.5 ms | s_extreme | 200 | 50 | **sac:pure_dr2@200x50/seed1** | 2.97 | 8.26 | 11 | [3, 19] | 4 % | 42 % | 24 % | 76 % | 0 % | nan | nan | 0.1 | 1078 |
| 5.5 ms | s_extreme | 200 | 50 | sac:blend_jpf_dr2@200x50/seed3 | 5.50 | 10.99 | 3 | [0, 8] | 3 % | 30 % | 14 % | 65 % | 21 % | 65 | 0.6 | 0.1 | 478 |
| 5.5 ms | s_extreme | 300 | 25 | jpf | 5.18 | 11.66 | 8 | [2, 14] | 4 % | 25 % | 15 % | 85 % | 0 % | 66 | 0.6 | 0.1 | 6 |
| 5.5 ms | s_extreme | 300 | 25 | sac:blend_jpf_sa_dr2@200x50/seed2 | 5.33 | 10.75 | 8 | [2, 14] | 3 % | 24 % | 15 % | 62 % | 23 % | 65 | 0.6 | 0.1 | 2336 |
| 5.5 ms | s_extreme | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed1 | 5.83 | 12.09 | 2 | [0, 5] | 4 % | 24 % | 16 % | 55 % | 29 % | 66 | 0.6 | 0.1 | 2056 |
| 5.5 ms | s_extreme | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed2 | 5.33 | 9.99 | 5 | [0, 9] | 3 % | 22 % | 17 % | 54 % | 29 % | 66 | 0.6 | 0.1 | 2064 |
| 5.5 ms | s_extreme | 300 | 25 | **sac:pure_dr2@200x50/seed1** | 3.64 | 7.89 | 9 | [3, 17] | 4 % | 29 % | 24 % | 76 % | 0 % | nan | nan | 0.1 | 3156 |
| 5.5 ms | s_extreme | 300 | 25 | sac:blend_jpf_dr2@200x50/seed3 | 4.77 | 9.97 | 6 | [2, 12] | 4 % | 26 % | 14 % | 65 % | 21 % | 66 | 0.6 | 0.1 | 1849 |


### f_rxslow

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | f_rxslow | 100 | 10 | jpf | 9.20 | 25.54 | 3 | [0, 8] | 13 % | 36 % | 27 % | 73 % | 0 % | 63 | 7.4 | 7.6 | 3714 |
| 5.5 ms | f_rxslow | 100 | 10 | sac:blend_jpf_sa_dr2@200x50/seed2 | 9.10 | 24.24 | 0 | [0, 0] | 9 % | 33 % | 27 % | 52 % | 22 % | 63 | 7.0 | 7.2 | 3734 |
| 5.5 ms | f_rxslow | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed1 | 9.98 | 24.97 | 0 | [0, 0] | 11 % | 34 % | 27 % | 51 % | 22 % | 64 | 7.0 | 7.2 | 3750 |
| 5.5 ms | f_rxslow | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed2 | 9.73 | 23.83 | 2 | [0, 5] | 13 % | 37 % | 26 % | 53 % | 22 % | 63 | 7.0 | 7.2 | 3743 |
| 5.5 ms | f_rxslow | 100 | 10 | sac:pure_dr2@200x50/seed1 | 11.01 | 26.58 | 0 | [0, 0] | 6 % | 39 % | 25 % | 75 % | 0 % | nan | nan | 7.2 | 3744 |
| 5.5 ms | f_rxslow | 100 | 10 | **sac:blend_jpf_dr2@200x50/seed3** | 8.85 | 19.36 | 5 | [0, 11] | 9 % | 38 % | 27 % | 47 % | 25 % | 64 | 7.0 | 7.2 | 3744 |
| 5.5 ms | f_rxslow | 200 | 50 | **jpf** | 1.17 | 4.26 | 55 | [44, 67] | 17 % | 56 % | 32 % | 68 % | 0 % | 67 | 6.8 | 6.7 | 5855 |
| 5.5 ms | f_rxslow | 200 | 50 | sac:blend_jpf_sa_dr2@200x50/seed2 | 1.20 | 2.77 | 36 | [25, 48] | 12 % | 68 % | 21 % | 17 % | 62 % | 68 | 6.5 | 6.4 | 5944 |
| 5.5 ms | f_rxslow | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed1 | 1.17 | 2.82 | 42 | [30, 55] | 10 % | 68 % | 29 % | 20 % | 51 % | 67 | 6.5 | 6.4 | 5929 |
| 5.5 ms | f_rxslow | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed2 | 1.23 | 3.27 | 47 | [34, 58] | 10 % | 68 % | 31 % | 22 % | 47 % | 67 | 6.5 | 6.5 | 5927 |
| 5.5 ms | f_rxslow | 200 | 50 | sac:pure_dr2@200x50/seed1 | 1.66 | 3.18 | 27 | [17, 38] | 5 % | 82 % | 18 % | 82 % | 0 % | nan | nan | 6.4 | 5952 |
| 5.5 ms | f_rxslow | 200 | 50 | sac:blend_jpf_dr2@200x50/seed3 | 1.18 | 2.34 | 44 | [31, 56] | 9 % | 65 % | 26 % | 26 % | 48 % | 68 | 6.5 | 6.4 | 5933 |
| 5.5 ms | f_rxslow | 300 | 25 | jpf | 0.92 | 2.54 | 62 | [50, 73] | 21 % | 79 % | 22 % | 78 % | 0 % | 71 | 8.0 | 8.2 | 13105 |
| 5.5 ms | f_rxslow | 300 | 25 | sac:blend_jpf_sa_dr2@200x50/seed2 | 1.01 | 2.54 | 58 | [45, 69] | 12 % | 64 % | 26 % | 23 % | 51 % | 71 | 7.6 | 7.8 | 13125 |
| 5.5 ms | f_rxslow | 300 | 25 | **sac:residual_jpf_sa_dr2@200x50/seed1** | 0.90 | 2.19 | 66 | [55, 77] | 11 % | 72 % | 28 % | 23 % | 49 % | 71 | 7.6 | 7.8 | 13122 |
| 5.5 ms | f_rxslow | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed2 | 0.91 | 2.42 | 59 | [47, 72] | 8 % | 69 % | 25 % | 32 % | 43 % | 71 | 7.6 | 7.8 | 13119 |
| 5.5 ms | f_rxslow | 300 | 25 | sac:pure_dr2@200x50/seed1 | 1.57 | 4.39 | 33 | [20, 45] | 5 % | 68 % | 21 % | 79 % | 0 % | nan | nan | 7.8 | 13130 |
| 5.5 ms | f_rxslow | 300 | 25 | sac:blend_jpf_dr2@200x50/seed3 | 1.04 | 2.43 | 56 | [44, 67] | 13 % | 68 % | 24 % | 28 % | 49 % | 71 | 7.6 | 7.8 | 13132 |


### realistic

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | realistic | 100 | 10 | jpf | 12.41 | 31.49 | 2 | [0, 5] | 12 % | 37 % | 23 % | 77 % | 0 % | 61 | 5.5 | 4.8 | 2305 |
| 5.5 ms | realistic | 100 | 10 | sac:blend_jpf_sa_dr2@200x50/seed2 | 10.15 | 23.19 | 2 | [0, 5] | 11 % | 35 % | 27 % | 56 % | 17 % | 62 | 4.7 | 3.6 | 2642 |
| 5.5 ms | realistic | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed1 | 11.72 | 24.78 | 2 | [0, 5] | 10 % | 33 % | 25 % | 57 % | 18 % | 62 | 4.7 | 3.7 | 2674 |
| 5.5 ms | realistic | 100 | 10 | sac:residual_jpf_sa_dr2@200x50/seed2 | 10.95 | 27.21 | 2 | [0, 5] | 11 % | 35 % | 26 % | 57 % | 17 % | 62 | 4.7 | 3.6 | 2611 |
| 5.5 ms | realistic | 100 | 10 | sac:pure_dr2@200x50/seed1 | 11.46 | 23.78 | 3 | [0, 8] | 8 % | 41 % | 25 % | 75 % | 0 % | nan | nan | 3.6 | 2661 |
| 5.5 ms | realistic | 100 | 10 | **sac:blend_jpf_dr2@200x50/seed3** | 9.28 | 20.03 | 6 | [2, 12] | 9 % | 36 % | 29 % | 49 % | 22 % | 62 | 4.7 | 3.6 | 2600 |
| 5.5 ms | realistic | 200 | 50 | **jpf** | 2.24 | 6.09 | 28 | [17, 41] | 18 % | 60 % | 22 % | 78 % | 0 % | 67 | 6.4 | 5.8 | 5648 |
| 5.5 ms | realistic | 200 | 50 | sac:blend_jpf_sa_dr2@200x50/seed2 | 2.62 | 4.99 | 16 | [8, 25] | 7 % | 56 % | 21 % | 53 % | 26 % | 70 | 5.4 | 4.4 | 5938 |
| 5.5 ms | realistic | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed1 | 3.70 | 8.70 | 8 | [2, 14] | 8 % | 47 % | 18 % | 53 % | 29 % | 69 | 5.4 | 4.4 | 5936 |
| 5.5 ms | realistic | 200 | 50 | sac:residual_jpf_sa_dr2@200x50/seed2 | 3.09 | 6.95 | 11 | [3, 19] | 9 % | 50 % | 26 % | 44 % | 30 % | 70 | 5.3 | 4.3 | 5966 |
| 5.5 ms | realistic | 200 | 50 | sac:pure_dr2@200x50/seed1 | 8.31 | 16.88 | 2 | [0, 5] | 5 % | 26 % | 20 % | 80 % | 0 % | nan | nan | 4.3 | 5974 |
| 5.5 ms | realistic | 200 | 50 | sac:blend_jpf_dr2@200x50/seed3 | 2.92 | 6.35 | 9 | [3, 17] | 9 % | 49 % | 20 % | 45 % | 35 % | 68 | 5.4 | 4.3 | 5957 |
| 5.5 ms | realistic | 300 | 25 | jpf | 1.10 | 2.75 | 52 | [39, 64] | 14 % | 61 % | 31 % | 69 % | 0 % | 65 | 2.9 | 2.4 | 619 |
| 5.5 ms | realistic | 300 | 25 | sac:blend_jpf_sa_dr2@200x50/seed2 | 0.90 | 2.43 | 66 | [53, 78] | 12 % | 65 % | 26 % | 32 % | 42 % | 65 | 2.5 | 2.1 | 2777 |
| 5.5 ms | realistic | 300 | 25 | **sac:residual_jpf_sa_dr2@200x50/seed1** | 0.67 | 1.77 | 80 | [69, 89] | 10 % | 70 % | 33 % | 29 % | 38 % | 65 | 2.5 | 2.1 | 2838 |
| 5.5 ms | realistic | 300 | 25 | sac:residual_jpf_sa_dr2@200x50/seed2 | 1.09 | 2.99 | 58 | [45, 69] | 11 % | 56 % | 27 % | 38 % | 35 % | 65 | 2.5 | 2.0 | 2841 |
| 5.5 ms | realistic | 300 | 25 | sac:pure_dr2@200x50/seed1 | 1.14 | 2.32 | 45 | [33, 56] | 4 % | 79 % | 19 % | 81 % | 0 % | nan | nan | 2.0 | 3185 |
| 5.5 ms | realistic | 300 | 25 | sac:blend_jpf_dr2@200x50/seed3 | 1.13 | 2.66 | 48 | [36, 59] | 12 % | 60 % | 23 % | 45 % | 32 % | 65 | 2.6 | 2.1 | 2641 |
