# Evaluation `wf4c` (2026-09-25)

Methods: lead, jpf, oracle, sac:runs/residual_jpf_pmix_smix_seed0_5ddc9d,runs/residual_jpf_pmix_smix_seed1_fd20f5, sac:runs/residual_jpf_ctrl_lead_pmix_smix_seed0_8af558 · profiles: nominal, harsh · cells (speed, size): (200, 50), (100, 10), (300, 25) · 96 paths per cell · eval seed 100000 (+ cell index; common random numbers per cell) · command clock 5.5 ms · checkpoint `latest.pt` · 957 s on 4 worker(s).

Metric: the app's Error % per path (flagged UI ticks / ticks, the twin's own counter); pass = Error % < 1 %; 95 % CI = percentile bootstrap over paths.  Classical names run through the classical grid evaluator (client-side in-flight guard, as `reports/classical.md`); `env:`, `oracle`, `sac:` and `base:` rows run inside `ChaseEnv` (one command per clock slot unless ChaseEnv's client-side in-flight guard (AckGuard, max_inflight 1, min_send 5 ms; the controller's own in-flight count when it has one) withholds it — `skip` = withheld slots); `base:` = the SAC run's base controller alone in that env (a = 0); SAC labels are `sac:<tag>@<train speed>x<train size>/seed<k>`.  Error budget columns as in `reports/classical.md`: `junction ±5` / `transient ±20` = share of flagged ticks near a path boundary; misses split into `timing` / `forecast` / `dither/clip`; `H` = forecast horizon, `d̂` / `d` = estimated / true send→apply delay (ms), `skip` = sends withheld by the guard.

## Headline

Profile **nominal**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:residual_jpf_ctrl_lead@200x50 | base:residual_jpf_ctrl_lead@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **jpf** 8.14 (7) | 6.81 ± 0.44 (3 ± 1) [2 seeds] | 9.62 ± 0.00 (3 ± 0) [2 seeds] | 8.34 (0) | 9.90 (3) | 0.00 (100) |
| 200 | 50 | **jpf** 1.05 (57) | 1.04 ± 0.08 (60 ± 1) [2 seeds] | 0.85 ± 0.00 (66 ± 0) [2 seeds] | 1.59 (27) | 1.72 (24) | 0.00 (100) |
| 300 | 25 | **jpf** 0.70 (76) | 0.70 ± 0.07 (74 ± 4) [2 seeds] | 0.86 ± 0.00 (68 ± 0) [2 seeds] | 1.29 (38) | 1.43 (27) | 0.00 (100) |

Profile **harsh**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | sac:residual_jpf_ctrl_lead@200x50 | base:residual_jpf_ctrl_lead@200x50 | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **lead** 4.96 (7) | 10.42 ± 0.15 (3 ± 2) [2 seeds] | 9.38 ± 0.00 (6 ± 0) [2 seeds] | 10.85 (3) | 9.52 (4) | 4.87 (74) |
| 200 | 50 | **jpf** 2.19 (28) | 4.33 ± 0.07 (16 ± 3) [2 seeds] | 4.10 ± 0.00 (34 ± 0) [2 seeds] | 4.31 (19) | 4.40 (19) | 2.07 (84) |
| 300 | 25 | **jpf** 1.93 (27) | 6.32 ± 0.90 (6 ± 4) [2 seeds] | 3.10 ± 0.00 (19 ± 0) [2 seeds] | 4.66 (0) | 3.10 (19) | 1.17 (86) |


## Paired differences

Baseline: **jpf** (paired over path index; negative Δ mean / positive Δ pass = better).

| profile | speed | size | method | n | Δ mean % [95 % CI] | Δ pass % [95 % CI] | win % |
|---|---|---|---|---|---|---|---|
| nominal | 100 | 10 | lead | 96 | +1.57 [+1.01, +2.11] | -4 [-9, +0] | 18 |
| nominal | 100 | 10 | oracle | 96 | -8.14 [-9.47, -6.85] | +93 [+86, +97] | 98 |
| nominal | 100 | 10 | sac:residual_jpf@200x50/seed0 | 96 | -1.78 [-2.63, -0.92] | -5 [-10, -1] | 58 |
| nominal | 100 | 10 | base:residual_jpf@200x50/seed0 | 96 | +1.48 [+0.76, +2.23] | -4 [-8, -1] | 31 |
| nominal | 100 | 10 | sac:residual_jpf@200x50/seed1 | 96 | -0.90 [-1.90, +0.09] | -4 [-10, +1] | 54 |
| nominal | 100 | 10 | base:residual_jpf@200x50/seed1 | 96 | +1.48 [+0.76, +2.23] | -4 [-8, -1] | 31 |
| nominal | 100 | 10 | sac:residual_jpf_ctrl_lead@200x50/seed0 | 96 | +0.19 [-0.58, +0.95] | -7 [-14, -3] | 39 |
| nominal | 100 | 10 | base:residual_jpf_ctrl_lead@200x50/seed0 | 96 | +1.75 [+1.09, +2.41] | -4 [-9, +0] | 25 |
| nominal | 200 | 50 | lead | 96 | +0.70 [+0.47, +0.92] | -29 [-41, -18] | 23 |
| nominal | 200 | 50 | oracle | 96 | -1.05 [-1.28, -0.83] | +43 [+32, +53] | 82 |
| nominal | 200 | 50 | sac:residual_jpf@200x50/seed0 | 96 | +0.07 [-0.23, +0.36] | +4 [-8, +17] | 40 |
| nominal | 200 | 50 | base:residual_jpf@200x50/seed0 | 96 | -0.20 [-0.47, +0.08] | +8 [-4, +21] | 53 |
| nominal | 200 | 50 | sac:residual_jpf@200x50/seed1 | 96 | -0.09 [-0.32, +0.14] | +2 [-10, +15] | 45 |
| nominal | 200 | 50 | base:residual_jpf@200x50/seed1 | 96 | -0.20 [-0.47, +0.08] | +8 [-4, +21] | 53 |
| nominal | 200 | 50 | sac:residual_jpf_ctrl_lead@200x50/seed0 | 96 | +0.54 [+0.25, +0.81] | -30 [-43, -17] | 26 |
| nominal | 200 | 50 | base:residual_jpf_ctrl_lead@200x50/seed0 | 96 | +0.67 [+0.37, +0.96] | -33 [-45, -21] | 24 |
| nominal | 300 | 25 | lead | 96 | +0.72 [+0.56, +0.88] | -46 [-56, -35] | 12 |
| nominal | 300 | 25 | oracle | 96 | -0.70 [-0.89, -0.54] | +24 [+16, +33] | 82 |
| nominal | 300 | 25 | sac:residual_jpf@200x50/seed0 | 96 | -0.07 [-0.23, +0.07] | +2 [-7, +10] | 42 |
| nominal | 300 | 25 | base:residual_jpf@200x50/seed0 | 96 | +0.16 [-0.04, +0.35] | -8 [-19, +2] | 36 |
| nominal | 300 | 25 | sac:residual_jpf@200x50/seed1 | 96 | +0.06 [-0.12, +0.23] | -5 [-16, +5] | 35 |
| nominal | 300 | 25 | base:residual_jpf@200x50/seed1 | 96 | +0.16 [-0.04, +0.35] | -8 [-19, +2] | 36 |
| nominal | 300 | 25 | sac:residual_jpf_ctrl_lead@200x50/seed0 | 96 | +0.59 [+0.40, +0.77] | -39 [-49, -28] | 21 |
| nominal | 300 | 25 | base:residual_jpf_ctrl_lead@200x50/seed0 | 96 | +0.72 [+0.51, +0.91] | -49 [-61, -36] | 16 |
| harsh | 100 | 10 | lead | 96 | -1.38 [-2.13, -0.63] | +2 [-3, +7] | 54 |
| harsh | 100 | 10 | oracle | 96 | -1.47 [-3.72, +0.85] | +69 [+59, +78] | 78 |
| harsh | 100 | 10 | sac:residual_jpf@200x50/seed0 | 96 | +3.93 [+1.58, +6.36] | -4 [-9, +0] | 45 |
| harsh | 100 | 10 | base:residual_jpf@200x50/seed0 | 96 | +3.04 [+0.74, +5.48] | +1 [-5, +8] | 52 |
| harsh | 100 | 10 | sac:residual_jpf@200x50/seed1 | 96 | +4.23 [+1.91, +6.64] | +0 [-6, +5] | 42 |
| harsh | 100 | 10 | base:residual_jpf@200x50/seed1 | 96 | +3.04 [+0.74, +5.48] | +1 [-5, +8] | 52 |
| harsh | 100 | 10 | sac:residual_jpf_ctrl_lead@200x50/seed0 | 96 | +4.51 [+2.19, +7.00] | -2 [-7, +3] | 43 |
| harsh | 100 | 10 | base:residual_jpf_ctrl_lead@200x50/seed0 | 96 | +3.18 [+0.89, +5.59] | -1 [-6, +4] | 44 |
| harsh | 200 | 50 | lead | 96 | +0.12 [-0.28, +0.52] | -6 [-15, +2] | 33 |
| harsh | 200 | 50 | oracle | 96 | -0.12 [-1.53, +1.71] | +56 [+44, +68] | 83 |
| harsh | 200 | 50 | sac:residual_jpf@200x50/seed0 | 96 | +2.07 [+0.66, +3.86] | -9 [-19, +0] | 33 |
| harsh | 200 | 50 | base:residual_jpf@200x50/seed0 | 96 | +1.91 [+0.48, +3.68] | +6 [-5, +19] | 45 |
| harsh | 200 | 50 | sac:residual_jpf@200x50/seed1 | 96 | +2.21 [+0.79, +4.00] | -15 [-25, -3] | 34 |
| harsh | 200 | 50 | base:residual_jpf@200x50/seed1 | 96 | +1.91 [+0.48, +3.68] | +6 [-5, +19] | 45 |
| harsh | 200 | 50 | sac:residual_jpf_ctrl_lead@200x50/seed0 | 96 | +2.12 [+0.76, +3.88] | -9 [-19, +0] | 41 |
| harsh | 200 | 50 | base:residual_jpf_ctrl_lead@200x50/seed0 | 96 | +2.21 [+0.82, +4.00] | -9 [-19, -1] | 35 |
| harsh | 300 | 25 | lead | 96 | +0.21 [-0.11, +0.53] | -3 [-11, +5] | 42 |
| harsh | 300 | 25 | oracle | 96 | -0.75 [-1.51, +0.08] | +59 [+49, +70] | 88 |
| harsh | 300 | 25 | sac:residual_jpf@200x50/seed0 | 96 | +3.49 [+2.63, +4.48] | -17 [-26, -8] | 14 |
| harsh | 300 | 25 | base:residual_jpf@200x50/seed0 | 96 | +1.18 [+0.45, +2.02] | -8 [-17, +0] | 36 |
| harsh | 300 | 25 | sac:residual_jpf@200x50/seed1 | 96 | +5.29 [+4.30, +6.31] | -25 [-34, -16] | 6 |
| harsh | 300 | 25 | base:residual_jpf@200x50/seed1 | 96 | +1.18 [+0.45, +2.02] | -8 [-17, +0] | 36 |
| harsh | 300 | 25 | sac:residual_jpf_ctrl_lead@200x50/seed0 | 96 | +2.74 [+2.02, +3.50] | -27 [-36, -18] | 11 |
| harsh | 300 | 25 | base:residual_jpf_ctrl_lead@200x50/seed0 | 96 | +1.18 [+0.45, +2.02] | -8 [-17, +0] | 36 |


## Full tables


### nominal

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | nominal | 100 | 10 | lead | 9.71 | 20.47 | 3 | [0, 7] | 7 % | 45 % | 18 % | 82 % | 0 % | 66 | 0.6 | 0.1 | 3 |
| 5.5 ms | nominal | 100 | 10 | jpf | 8.14 | 20.22 | 7 | [3, 12] | 14 % | 33 % | 28 % | 72 % | 0 % | 56 | 0.6 | 0.1 | 3 |
| 5.5 ms | nominal | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 158 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_jpf@200x50/seed0 | 6.37 | 15.69 | 2 | [0, 5] | 15 % | 46 % | 29 % | 50 % | 21 % | 57 | 0.6 | 0.1 | 212 |
| 5.5 ms | nominal | 100 | 10 | base:residual_jpf@200x50/seed0 | 9.62 | 23.07 | 3 | [0, 7] | 15 % | 38 % | 27 % | 73 % | 0 % | 56 | 0.6 | 0.1 | 208 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_jpf@200x50/seed1 | 7.25 | 19.97 | 3 | [0, 7] | 15 % | 49 % | 28 % | 56 % | 16 % | 57 | 0.6 | 0.1 | 206 |
| 5.5 ms | nominal | 100 | 10 | base:residual_jpf@200x50/seed1 | 9.62 | 23.07 | 3 | [0, 7] | 15 % | 38 % | 27 % | 73 % | 0 % | 56 | 0.6 | 0.1 | 208 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_jpf_ctrl_lead@200x50/seed0 | 8.34 | 18.54 | 0 | [0, 0] | 9 % | 54 % | 22 % | 69 % | 9 % | 66 | 0.6 | 0.1 | 169 |
| 5.5 ms | nominal | 100 | 10 | base:residual_jpf_ctrl_lead@200x50/seed0 | 9.90 | 22.48 | 3 | [0, 7] | 7 % | 42 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 193 |
| 5.5 ms | nominal | 200 | 50 | lead | 1.74 | 3.18 | 28 | [20, 38] | 5 % | 85 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | nominal | 200 | 50 | jpf | 1.05 | 3.26 | 57 | [47, 68] | 35 % | 80 % | 36 % | 64 % | 0 % | 61 | 0.6 | 0.1 | 0 |
| 5.5 ms | nominal | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 495 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_jpf@200x50/seed0 | 1.11 | 3.43 | 61 | [51, 71] | 20 % | 75 % | 22 % | 47 % | 30 % | 61 | 0.6 | 0.1 | 779 |
| 5.5 ms | nominal | 200 | 50 | base:residual_jpf@200x50/seed0 | 0.85 | 2.68 | 66 | [56, 75] | 30 % | 74 % | 38 % | 62 % | 0 % | 61 | 0.6 | 0.1 | 800 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_jpf@200x50/seed1 | 0.96 | 2.63 | 59 | [50, 69] | 14 % | 65 % | 30 % | 34 % | 36 % | 61 | 0.6 | 0.1 | 628 |
| 5.5 ms | nominal | 200 | 50 | base:residual_jpf@200x50/seed1 | 0.85 | 2.68 | 66 | [56, 75] | 30 % | 74 % | 38 % | 62 % | 0 % | 61 | 0.6 | 0.1 | 800 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_jpf_ctrl_lead@200x50/seed0 | 1.59 | 3.39 | 27 | [19, 36] | 3 % | 81 % | 13 % | 80 % | 7 % | 66 | 0.6 | 0.1 | 801 |
| 5.5 ms | nominal | 200 | 50 | base:residual_jpf_ctrl_lead@200x50/seed0 | 1.72 | 3.39 | 24 | [16, 33] | 4 % | 83 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 766 |
| 5.5 ms | nominal | 300 | 25 | lead | 1.42 | 2.78 | 30 | [21, 40] | 5 % | 79 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 7 |
| 5.5 ms | nominal | 300 | 25 | jpf | 0.70 | 2.23 | 76 | [68, 83] | 21 % | 65 % | 34 % | 66 % | 0 % | 62 | 0.6 | 0.1 | 5 |
| 5.5 ms | nominal | 300 | 25 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 1518 |
| 5.5 ms | nominal | 300 | 25 | sac:residual_jpf@200x50/seed0 | 0.63 | 1.56 | 78 | [70, 86] | 14 % | 76 % | 34 % | 22 % | 44 % | 63 | 0.6 | 0.1 | 2264 |
| 5.5 ms | nominal | 300 | 25 | base:residual_jpf@200x50/seed0 | 0.86 | 2.84 | 68 | [58, 77] | 18 % | 61 % | 33 % | 67 % | 0 % | 63 | 0.6 | 0.1 | 2351 |
| 5.5 ms | nominal | 300 | 25 | sac:residual_jpf@200x50/seed1 | 0.76 | 1.81 | 71 | [61, 79] | 12 % | 67 % | 30 % | 28 % | 41 % | 63 | 0.6 | 0.1 | 2276 |
| 5.5 ms | nominal | 300 | 25 | base:residual_jpf@200x50/seed1 | 0.86 | 2.84 | 68 | [58, 77] | 18 % | 61 % | 33 % | 67 % | 0 % | 63 | 0.6 | 0.1 | 2351 |
| 5.5 ms | nominal | 300 | 25 | sac:residual_jpf_ctrl_lead@200x50/seed0 | 1.29 | 2.45 | 38 | [28, 47] | 5 % | 82 % | 11 % | 83 % | 7 % | 66 | 0.6 | 0.1 | 2154 |
| 5.5 ms | nominal | 300 | 25 | base:residual_jpf_ctrl_lead@200x50/seed0 | 1.43 | 2.56 | 27 | [19, 36] | 5 % | 79 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 2418 |


### harsh

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | harsh | 100 | 10 | lead | 4.96 | 10.82 | 7 | [2, 12] | 19 % | 62 % | 21 % | 79 % | 0 % | 63 | 3.9 | 3.5 | 1648 |
| 5.5 ms | harsh | 100 | 10 | jpf | 6.34 | 13.51 | 5 | [1, 10] | 17 % | 51 % | 29 % | 71 % | 0 % | 55 | 3.9 | 3.5 | 1611 |
| 5.5 ms | harsh | 100 | 10 | **oracle** | 4.87 | 31.21 | 74 | [65, 82] | 4 % | 10 % | 3 % | 97 % | 0 % | nan | nan | 2.4 | 3091 |
| 5.5 ms | harsh | 100 | 10 | sac:residual_jpf@200x50/seed0 | 10.27 | 38.09 | 1 | [0, 3] | 10 % | 30 % | 19 % | 26 % | 54 % | 61 | 2.7 | 2.4 | 3265 |
| 5.5 ms | harsh | 100 | 10 | base:residual_jpf@200x50/seed0 | 9.38 | 37.42 | 6 | [2, 11] | 11 % | 30 % | 14 % | 39 % | 47 % | 61 | 2.7 | 2.4 | 3262 |
| 5.5 ms | harsh | 100 | 10 | sac:residual_jpf@200x50/seed1 | 10.57 | 38.09 | 5 | [1, 10] | 11 % | 30 % | 21 % | 25 % | 53 % | 57 | 2.8 | 2.4 | 3119 |
| 5.5 ms | harsh | 100 | 10 | base:residual_jpf@200x50/seed1 | 9.38 | 37.42 | 6 | [2, 11] | 11 % | 30 % | 14 % | 39 % | 47 % | 61 | 2.7 | 2.4 | 3262 |
| 5.5 ms | harsh | 100 | 10 | sac:residual_jpf_ctrl_lead@200x50/seed0 | 10.85 | 37.75 | 3 | [0, 7] | 10 % | 30 % | 22 % | 29 % | 49 % | 64 | 2.8 | 2.4 | 3190 |
| 5.5 ms | harsh | 100 | 10 | base:residual_jpf_ctrl_lead@200x50/seed0 | 9.52 | 33.14 | 4 | [1, 8] | 10 % | 36 % | 12 % | 41 % | 46 % | 64 | 2.7 | 2.4 | 3272 |
| 5.5 ms | harsh | 200 | 50 | lead | 2.31 | 5.28 | 22 | [14, 30] | 5 % | 65 % | 16 % | 84 % | 0 % | 71 | 5.8 | 5.5 | 12738 |
| 5.5 ms | harsh | 200 | 50 | jpf | 2.19 | 5.61 | 28 | [19, 38] | 7 % | 53 % | 19 % | 81 % | 0 % | 68 | 5.8 | 5.4 | 12727 |
| 5.5 ms | harsh | 200 | 50 | **oracle** | 2.07 | 11.39 | 84 | [77, 92] | 5 % | 14 % | 2 % | 98 % | 0 % | nan | nan | 4.8 | 13793 |
| 5.5 ms | harsh | 200 | 50 | sac:residual_jpf@200x50/seed0 | 4.26 | 13.11 | 19 | [11, 27] | 8 % | 32 % | 14 % | 17 % | 68 % | 66 | 5.2 | 4.8 | 13824 |
| 5.5 ms | harsh | 200 | 50 | base:residual_jpf@200x50/seed0 | 4.10 | 13.61 | 34 | [25, 44] | 6 % | 29 % | 11 % | 41 % | 49 % | 67 | 5.1 | 4.8 | 14079 |
| 5.5 ms | harsh | 200 | 50 | sac:residual_jpf@200x50/seed1 | 4.40 | 12.86 | 14 | [7, 21] | 7 % | 31 % | 15 % | 21 % | 63 % | 67 | 5.1 | 4.8 | 13779 |
| 5.5 ms | harsh | 200 | 50 | base:residual_jpf@200x50/seed1 | 4.10 | 13.61 | 34 | [25, 44] | 6 % | 29 % | 11 % | 41 % | 49 % | 67 | 5.1 | 4.8 | 14079 |
| 5.5 ms | harsh | 200 | 50 | sac:residual_jpf_ctrl_lead@200x50/seed0 | 4.31 | 13.19 | 19 | [11, 27] | 4 % | 33 % | 12 % | 34 % | 54 % | 71 | 5.2 | 4.8 | 13851 |
| 5.5 ms | harsh | 200 | 50 | base:residual_jpf_ctrl_lead@200x50/seed0 | 4.40 | 12.10 | 19 | [11, 27] | 5 % | 39 % | 9 % | 47 % | 44 % | 71 | 5.1 | 4.8 | 13951 |
| 5.5 ms | harsh | 300 | 25 | lead | 2.14 | 4.60 | 24 | [16, 32] | 9 % | 54 % | 19 % | 81 % | 0 % | 75 | 8.7 | 8.7 | 31669 |
| 5.5 ms | harsh | 300 | 25 | jpf | 1.93 | 4.38 | 27 | [19, 36] | 13 % | 55 % | 20 % | 80 % | 0 % | 74 | 8.7 | 8.7 | 31636 |
| 5.5 ms | harsh | 300 | 25 | **oracle** | 1.17 | 9.48 | 86 | [79, 93] | 8 % | 22 % | 2 % | 98 % | 0 % | nan | nan | 8.4 | 31997 |
| 5.5 ms | harsh | 300 | 25 | sac:residual_jpf@200x50/seed0 | 5.42 | 16.64 | 10 | [5, 17] | 4 % | 20 % | 28 % | 29 % | 43 % | 57 | 8.3 | 8.3 | 31972 |
| 5.5 ms | harsh | 300 | 25 | base:residual_jpf@200x50/seed0 | 3.10 | 11.01 | 19 | [11, 27] | 8 % | 41 % | 11 % | 55 % | 34 % | 75 | 8.3 | 8.3 | 32026 |
| 5.5 ms | harsh | 300 | 25 | sac:residual_jpf@200x50/seed1 | 7.22 | 16.39 | 2 | [0, 5] | 3 % | 16 % | 30 % | 28 % | 42 % | 56 | 8.3 | 8.3 | 32058 |
| 5.5 ms | harsh | 300 | 25 | base:residual_jpf@200x50/seed1 | 3.10 | 11.01 | 19 | [11, 27] | 8 % | 41 % | 11 % | 55 % | 34 % | 75 | 8.3 | 8.3 | 32026 |
| 5.5 ms | harsh | 300 | 25 | sac:residual_jpf_ctrl_lead@200x50/seed0 | 4.66 | 11.73 | 0 | [0, 0] | 6 % | 27 % | 26 % | 25 % | 49 % | 75 | 8.3 | 8.3 | 31984 |
| 5.5 ms | harsh | 300 | 25 | base:residual_jpf_ctrl_lead@200x50/seed0 | 3.10 | 11.01 | 19 | [11, 27] | 8 % | 41 % | 11 % | 55 % | 34 % | 75 | 8.3 | 8.3 | 32026 |
