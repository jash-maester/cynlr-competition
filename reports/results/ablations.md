# Evaluation `ablations` (2026-09-25)

Methods: lead, oracle, sac:runs/residual_lead_nominal_s200z50_seed0_0f5420,runs/residual_lead_nominal_s200z50_seed1_2f8fd1,runs/residual_lead_nominal_s200z50_seed2_f802c1, sac:runs/residual_lead_nominal_s100z10_seed0_ab3d96, sac:runs/residual_aug_nominal_s200z50_seed0_6ac898, sac:runs/residual_aug_aux_nominal_s200z50_seed0_db30b0, sac:runs/residual_nstep_nominal_s200z50_seed0_e0a130, sac:runs/residual_aug_nominal_s100z10_seed0_ec3311, sac:runs/residual_aug_aux_nominal_s100z10_seed0_451f43, sac:runs/residual_nstep_nominal_s100z10_seed0_6a3d41 · profiles: nominal · cells (speed, size): (200, 50), (100, 10) · 96 paths per cell · eval seed 100000 (+ cell index; common random numbers per cell) · command clock 5.5 ms · checkpoint `latest.pt` · 1078 s on 2 worker(s).

Metric: the app's Error % per path (flagged UI ticks / ticks, the twin's own counter); pass = Error % < 1 %; 95 % CI = percentile bootstrap over paths.  Classical names run through the classical grid evaluator (client-side in-flight guard, as `reports/classical.md`); `env:`, `oracle`, `sac:` and `base:` rows run inside `ChaseEnv` (one command per clock slot unless ChaseEnv's client-side in-flight guard (AckGuard, max_inflight 1, min_send 5 ms; the controller's own in-flight count when it has one) withholds it — `skip` = withheld slots); `base:` = the SAC run's base controller alone in that env (a = 0); SAC labels are `sac:<tag>@<train speed>x<train size>/seed<k>`.  Error budget columns as in `reports/classical.md`: `junction ±5` / `transient ±20` = share of flagged ticks near a path boundary; misses split into `timing` / `forecast` / `dither/clip`; `H` = forecast horizon, `d̂` / `d` = estimated / true send→apply delay (ms), `skip` = sends withheld by the guard.

## Headline

Profile **nominal**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_lead@200x50 | base:residual_lead@200x50 | sac:residual_lead@100x10 | base:residual_lead@100x10 | sac:residual_aug@200x50 | base:residual_aug@200x50 | sac:residual_aug_aux@200x50 | base:residual_aug_aux@200x50 | sac:residual_nstep@200x50 | base:residual_nstep@200x50 | sac:residual_aug@100x10 | base:residual_aug@100x10 | sac:residual_aug_aux@100x10 | base:residual_aug_aux@100x10 | sac:residual_nstep@100x10 | base:residual_nstep@100x10 | oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 10 | **lead** 9.71 (3) | 12.33 ± 0.73 (1 ± 1) [3 seeds] | 9.90 ± 0.00 (3 ± 0) [3 seeds] | 6.71 (5) | 9.90 (3) | 11.06 (4) | 9.90 (3) | 11.27 (1) | 9.90 (3) | 11.99 (2) | 9.90 (3) | 7.20 (4) | 9.90 (3) | 6.46 (3) | 9.90 (3) | 7.74 (4) | 9.90 (3) | 0.00 (100) |
| 200 | 50 | **lead** 1.74 (28) | 1.50 ± 0.06 (33 ± 2) [3 seeds] | 1.72 ± 0.00 (24 ± 0) [3 seeds] | 2.23 (18) | 1.72 (24) | 1.41 (31) | 1.72 (24) | 1.45 (35) | 1.72 (24) | 1.60 (33) | 1.72 (24) | 1.85 (28) | 1.72 (24) | 1.66 (31) | 1.72 (24) | 1.75 (26) | 1.72 (24) | 0.00 (100) |


## Paired differences

Baseline: **lead** (paired over path index; negative Δ mean / positive Δ pass = better).

| profile | speed | size | method | n | Δ mean % [95 % CI] | Δ pass % [95 % CI] | win % |
|---|---|---|---|---|---|---|---|
| nominal | 100 | 10 | oracle | 96 | -9.71 [-10.99, -8.54] | +97 [+93, +100] | 97 |
| nominal | 100 | 10 | sac:residual_lead@200x50/seed0 | 96 | +3.65 [+2.65, +4.78] | -2 [-5, +0] | 26 |
| nominal | 100 | 10 | base:residual_lead@200x50/seed0 | 96 | +0.18 [-0.35, +0.74] | +0 [+0, +0] | 43 |
| nominal | 100 | 10 | sac:residual_lead@200x50/seed1 | 96 | +2.16 [+1.34, +3.04] | -3 [-7, +0] | 27 |
| nominal | 100 | 10 | base:residual_lead@200x50/seed1 | 96 | +0.18 [-0.35, +0.74] | +0 [+0, +0] | 43 |
| nominal | 100 | 10 | sac:residual_lead@200x50/seed2 | 96 | +2.04 [+1.25, +2.80] | +0 [-4, +4] | 29 |
| nominal | 100 | 10 | base:residual_lead@200x50/seed2 | 96 | +0.18 [-0.35, +0.74] | +0 [+0, +0] | 43 |
| nominal | 100 | 10 | sac:residual_lead@100x10/seed0 | 96 | -3.01 [-3.81, -2.25] | +2 [+0, +5] | 72 |
| nominal | 100 | 10 | base:residual_lead@100x10/seed0 | 96 | +0.18 [-0.35, +0.74] | +0 [+0, +0] | 43 |
| nominal | 100 | 10 | sac:residual_aug@200x50/seed0 | 96 | +1.35 [+0.62, +2.11] | +1 [+0, +3] | 32 |
| nominal | 100 | 10 | base:residual_aug@200x50/seed0 | 96 | +0.18 [-0.35, +0.74] | +0 [+0, +0] | 43 |
| nominal | 100 | 10 | sac:residual_aug_aux@200x50/seed0 | 96 | +1.56 [+0.80, +2.33] | -2 [-5, +0] | 34 |
| nominal | 100 | 10 | base:residual_aug_aux@200x50/seed0 | 96 | +0.18 [-0.35, +0.74] | +0 [+0, +0] | 43 |
| nominal | 100 | 10 | sac:residual_nstep@200x50/seed0 | 96 | +2.28 [+1.34, +3.26] | -1 [-5, +2] | 32 |
| nominal | 100 | 10 | base:residual_nstep@200x50/seed0 | 96 | +0.18 [-0.35, +0.74] | +0 [+0, +0] | 43 |
| nominal | 100 | 10 | sac:residual_aug@100x10/seed0 | 96 | -2.51 [-3.30, -1.77] | +1 [+0, +3] | 74 |
| nominal | 100 | 10 | base:residual_aug@100x10/seed0 | 96 | +0.18 [-0.35, +0.74] | +0 [+0, +0] | 43 |
| nominal | 100 | 10 | sac:residual_aug_aux@100x10/seed0 | 96 | -3.25 [-4.03, -2.47] | +0 [+0, +0] | 77 |
| nominal | 100 | 10 | base:residual_aug_aux@100x10/seed0 | 96 | +0.18 [-0.35, +0.74] | +0 [+0, +0] | 43 |
| nominal | 100 | 10 | sac:residual_nstep@100x10/seed0 | 96 | -1.97 [-2.64, -1.34] | +1 [-2, +5] | 69 |
| nominal | 100 | 10 | base:residual_nstep@100x10/seed0 | 96 | +0.18 [-0.35, +0.74] | +0 [+0, +0] | 43 |
| nominal | 200 | 50 | oracle | 96 | -1.74 [-1.96, -1.53] | +72 [+62, +80] | 93 |
| nominal | 200 | 50 | sac:residual_lead@200x50/seed0 | 96 | -0.20 [-0.43, +0.01] | +3 [-7, +13] | 54 |
| nominal | 200 | 50 | base:residual_lead@200x50/seed0 | 96 | -0.02 [-0.26, +0.20] | -4 [-11, +3] | 44 |
| nominal | 200 | 50 | sac:residual_lead@200x50/seed1 | 96 | -0.21 [-0.45, +0.02] | +7 [-2, +17] | 51 |
| nominal | 200 | 50 | base:residual_lead@200x50/seed1 | 96 | -0.02 [-0.26, +0.20] | -4 [-11, +3] | 44 |
| nominal | 200 | 50 | sac:residual_lead@200x50/seed2 | 96 | -0.33 [-0.52, -0.13] | +4 [-5, +12] | 58 |
| nominal | 200 | 50 | base:residual_lead@200x50/seed2 | 96 | -0.02 [-0.26, +0.20] | -4 [-11, +3] | 44 |
| nominal | 200 | 50 | sac:residual_lead@100x10/seed0 | 96 | +0.49 [+0.22, +0.77] | -10 [-21, -1] | 35 |
| nominal | 200 | 50 | base:residual_lead@100x10/seed0 | 96 | -0.02 [-0.26, +0.20] | -4 [-11, +3] | 44 |
| nominal | 200 | 50 | sac:residual_aug@200x50/seed0 | 96 | -0.33 [-0.54, -0.11] | +3 [-7, +14] | 58 |
| nominal | 200 | 50 | base:residual_aug@200x50/seed0 | 96 | -0.02 [-0.26, +0.20] | -4 [-11, +3] | 44 |
| nominal | 200 | 50 | sac:residual_aug_aux@200x50/seed0 | 96 | -0.29 [-0.53, -0.06] | +7 [-2, +18] | 53 |
| nominal | 200 | 50 | base:residual_aug_aux@200x50/seed0 | 96 | -0.02 [-0.26, +0.20] | -4 [-11, +3] | 44 |
| nominal | 200 | 50 | sac:residual_nstep@200x50/seed0 | 96 | -0.14 [-0.39, +0.10] | +5 [-4, +15] | 57 |
| nominal | 200 | 50 | base:residual_nstep@200x50/seed0 | 96 | -0.02 [-0.26, +0.20] | -4 [-11, +3] | 44 |
| nominal | 200 | 50 | sac:residual_aug@100x10/seed0 | 96 | +0.10 [-0.14, +0.35] | +0 [-9, +9] | 46 |
| nominal | 200 | 50 | base:residual_aug@100x10/seed0 | 96 | -0.02 [-0.26, +0.20] | -4 [-11, +3] | 44 |
| nominal | 200 | 50 | sac:residual_aug_aux@100x10/seed0 | 96 | -0.08 [-0.31, +0.14] | +3 [-7, +13] | 47 |
| nominal | 200 | 50 | base:residual_aug_aux@100x10/seed0 | 96 | -0.02 [-0.26, +0.20] | -4 [-11, +3] | 44 |
| nominal | 200 | 50 | sac:residual_nstep@100x10/seed0 | 96 | +0.01 [-0.21, +0.24] | -2 [-11, +7] | 49 |
| nominal | 200 | 50 | base:residual_nstep@100x10/seed0 | 96 | -0.02 [-0.26, +0.20] | -4 [-11, +3] | 44 |


## Full tables


### nominal

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | nominal | 100 | 10 | lead | 9.71 | 20.47 | 3 | [0, 7] | 7 % | 45 % | 18 % | 82 % | 0 % | 66 | 0.6 | 0.1 | 3 |
| 5.5 ms | nominal | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 158 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_lead@200x50/seed0 | 13.36 | 30.12 | 1 | [0, 3] | 6 % | 34 % | 21 % | 54 % | 25 % | 66 | 0.6 | 0.1 | 213 |
| 5.5 ms | nominal | 100 | 10 | base:residual_lead@200x50/seed0 | 9.90 | 22.48 | 3 | [0, 7] | 7 % | 42 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 193 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_lead@200x50/seed1 | 11.87 | 25.42 | 0 | [0, 0] | 6 % | 35 % | 23 % | 56 % | 20 % | 66 | 0.6 | 0.1 | 176 |
| 5.5 ms | nominal | 100 | 10 | base:residual_lead@200x50/seed1 | 9.90 | 22.48 | 3 | [0, 7] | 7 % | 42 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 193 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_lead@200x50/seed2 | 11.75 | 28.36 | 3 | [0, 7] | 7 % | 37 % | 23 % | 57 % | 20 % | 66 | 0.6 | 0.1 | 243 |
| 5.5 ms | nominal | 100 | 10 | base:residual_lead@200x50/seed2 | 9.90 | 22.48 | 3 | [0, 7] | 7 % | 42 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 193 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_lead@100x10/seed0 | 6.71 | 15.44 | 5 | [1, 10] | 10 % | 62 % | 21 % | 74 % | 4 % | 66 | 0.6 | 0.1 | 209 |
| 5.5 ms | nominal | 100 | 10 | base:residual_lead@100x10/seed0 | 9.90 | 22.48 | 3 | [0, 7] | 7 % | 42 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 193 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_aug@200x50/seed0 | 11.06 | 24.16 | 4 | [1, 8] | 6 % | 38 % | 23 % | 63 % | 14 % | 66 | 0.6 | 0.1 | 177 |
| 5.5 ms | nominal | 100 | 10 | base:residual_aug@200x50/seed0 | 9.90 | 22.48 | 3 | [0, 7] | 7 % | 42 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 193 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_aug_aux@200x50/seed0 | 11.27 | 23.49 | 1 | [0, 3] | 6 % | 37 % | 26 % | 57 % | 17 % | 66 | 0.6 | 0.1 | 209 |
| 5.5 ms | nominal | 100 | 10 | base:residual_aug_aux@200x50/seed0 | 9.90 | 22.48 | 3 | [0, 7] | 7 % | 42 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 193 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_nstep@200x50/seed0 | 11.99 | 25.59 | 2 | [0, 5] | 7 % | 37 % | 30 % | 52 % | 18 % | 66 | 0.6 | 0.1 | 142 |
| 5.5 ms | nominal | 100 | 10 | base:residual_nstep@200x50/seed0 | 9.90 | 22.48 | 3 | [0, 7] | 7 % | 42 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 193 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_aug@100x10/seed0 | 7.20 | 15.44 | 4 | [1, 8] | 10 % | 59 % | 21 % | 74 % | 5 % | 66 | 0.6 | 0.1 | 197 |
| 5.5 ms | nominal | 100 | 10 | base:residual_aug@100x10/seed0 | 9.90 | 22.48 | 3 | [0, 7] | 7 % | 42 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 193 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_aug_aux@100x10/seed0 | 6.46 | 12.00 | 3 | [0, 7] | 10 % | 62 % | 21 % | 74 % | 5 % | 66 | 0.6 | 0.1 | 196 |
| 5.5 ms | nominal | 100 | 10 | base:residual_aug_aux@100x10/seed0 | 9.90 | 22.48 | 3 | [0, 7] | 7 % | 42 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 193 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_nstep@100x10/seed0 | 7.74 | 18.37 | 4 | [1, 8] | 9 % | 52 % | 32 % | 63 % | 5 % | 66 | 0.6 | 0.1 | 229 |
| 5.5 ms | nominal | 100 | 10 | base:residual_nstep@100x10/seed0 | 9.90 | 22.48 | 3 | [0, 7] | 7 % | 42 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 193 |
| 5.5 ms | nominal | 200 | 50 | lead | 1.74 | 3.18 | 28 | [20, 38] | 5 % | 85 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | nominal | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 495 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_lead@200x50/seed0 | 1.55 | 2.93 | 31 | [22, 41] | 4 % | 83 % | 10 % | 82 % | 8 % | 66 | 0.6 | 0.1 | 810 |
| 5.5 ms | nominal | 200 | 50 | base:residual_lead@200x50/seed0 | 1.72 | 3.39 | 24 | [16, 33] | 4 % | 83 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 766 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_lead@200x50/seed1 | 1.53 | 3.43 | 35 | [27, 46] | 4 % | 79 % | 11 % | 84 % | 5 % | 66 | 0.6 | 0.1 | 698 |
| 5.5 ms | nominal | 200 | 50 | base:residual_lead@200x50/seed1 | 1.72 | 3.39 | 24 | [16, 33] | 4 % | 83 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 766 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_lead@200x50/seed2 | 1.42 | 3.22 | 32 | [23, 42] | 3 % | 81 % | 14 % | 79 % | 7 % | 66 | 0.6 | 0.1 | 764 |
| 5.5 ms | nominal | 200 | 50 | base:residual_lead@200x50/seed2 | 1.72 | 3.39 | 24 | [16, 33] | 4 % | 83 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 766 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_lead@100x10/seed0 | 2.23 | 4.35 | 18 | [10, 25] | 6 % | 69 % | 15 % | 64 % | 21 % | 66 | 0.6 | 0.1 | 578 |
| 5.5 ms | nominal | 200 | 50 | base:residual_lead@100x10/seed0 | 1.72 | 3.39 | 24 | [16, 33] | 4 % | 83 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 766 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_aug@200x50/seed0 | 1.41 | 2.84 | 31 | [23, 41] | 4 % | 85 % | 11 % | 82 % | 7 % | 66 | 0.6 | 0.1 | 764 |
| 5.5 ms | nominal | 200 | 50 | base:residual_aug@200x50/seed0 | 1.72 | 3.39 | 24 | [16, 33] | 4 % | 83 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 766 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_aug_aux@200x50/seed0 | 1.45 | 3.18 | 35 | [26, 46] | 3 % | 80 % | 13 % | 83 % | 4 % | 66 | 0.6 | 0.1 | 760 |
| 5.5 ms | nominal | 200 | 50 | base:residual_aug_aux@200x50/seed0 | 1.72 | 3.39 | 24 | [16, 33] | 4 % | 83 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 766 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_nstep@200x50/seed0 | 1.60 | 3.51 | 33 | [24, 44] | 3 % | 73 % | 19 % | 75 % | 5 % | 66 | 0.6 | 0.1 | 1069 |
| 5.5 ms | nominal | 200 | 50 | base:residual_nstep@200x50/seed0 | 1.72 | 3.39 | 24 | [16, 33] | 4 % | 83 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 766 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_aug@100x10/seed0 | 1.85 | 3.64 | 28 | [19, 36] | 7 % | 79 % | 14 % | 71 % | 15 % | 66 | 0.6 | 0.1 | 759 |
| 5.5 ms | nominal | 200 | 50 | base:residual_aug@100x10/seed0 | 1.72 | 3.39 | 24 | [16, 33] | 4 % | 83 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 766 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_aug_aux@100x10/seed0 | 1.66 | 3.05 | 31 | [22, 41] | 3 % | 76 % | 12 % | 81 % | 6 % | 66 | 0.6 | 0.1 | 580 |
| 5.5 ms | nominal | 200 | 50 | base:residual_aug_aux@100x10/seed0 | 1.72 | 3.39 | 24 | [16, 33] | 4 % | 83 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 766 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_nstep@100x10/seed0 | 1.75 | 3.85 | 26 | [18, 35] | 3 % | 69 % | 16 % | 71 % | 13 % | 66 | 0.6 | 0.1 | 692 |
| 5.5 ms | nominal | 200 | 50 | base:residual_nstep@100x10/seed0 | 1.72 | 3.39 | 24 | [16, 33] | 4 % | 83 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 766 |
