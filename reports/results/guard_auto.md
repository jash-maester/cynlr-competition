# Evaluation `guard_auto` (2026-09-25)

Methods: env:jpf, sac:runs/residual_jpf_pmix_smix_seed0_5ddc9d,runs/residual_jpf_pmix_smix_seed1_fd20f5 · profiles: harsh · cells (speed, size): (200, 50), (100, 10), (300, 25) · 96 paths per cell · eval seed 100000 (+ cell index; common random numbers per cell) · command clock 5.5 ms · checkpoint `latest.pt` · 370 s on 4 worker(s).

Metric: the app's Error % per path (flagged UI ticks / ticks, the twin's own counter); pass = Error % < 1 %; 95 % CI = percentile bootstrap over paths.  Classical names run through the classical grid evaluator (client-side in-flight guard, as `reports/classical.md`); `env:`, `oracle`, `sac:` and `base:` rows run inside `ChaseEnv` (one command per clock slot unless ChaseEnv's client-side in-flight guard (AckGuard, max_inflight 1, min_send 5 ms; the controller's own in-flight count when it has one) withholds it — `skip` = withheld slots); `base:` = the SAC run's base controller alone in that env (a = 0); SAC labels are `sac:<tag>@<train speed>x<train size>/seed<k>`.  Error budget columns as in `reports/classical.md`: `junction ±5` / `transient ±20` = share of flagged ticks near a path boundary; misses split into `timing` / `forecast` / `dither/clip`; `H` = forecast horizon, `d̂` / `d` = estimated / true send→apply delay (ms), `skip` = sends withheld by the guard.

## Headline

Profile **harsh**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | env:jpf |
|---|---|---|---|---|---|
| 100 | 10 | - | 11.39 ± 0.26 (5 ± 4) [2 seeds] | 9.09 ± 0.00 (5 ± 0) [2 seeds] | 9.42 (17) |
| 200 | 50 | - | 4.83 ± 0.47 (17 ± 5) [2 seeds] | 4.40 ± 0.00 (20 ± 0) [2 seeds] | 3.94 (30) |
| 300 | 25 | - | 6.45 ± 0.19 (6 ± 1) [2 seeds] | 2.92 ± 0.00 (31 ± 0) [2 seeds] | 2.97 (24) |


## Paired differences

Baseline: **env:jpf** (paired over path index; negative Δ mean / positive Δ pass = better).

| profile | speed | size | method | n | Δ mean % [95 % CI] | Δ pass % [95 % CI] | win % |
|---|---|---|---|---|---|---|---|
| harsh | 100 | 10 | sac:residual_jpf@200x50/seed0 | 96 | +1.71 [+0.74, +2.65] | -16 [-24, -8] | 28 |
| harsh | 100 | 10 | base:residual_jpf@200x50/seed0 | 96 | -0.33 [-1.08, +0.41] | -11 [-20, -3] | 47 |
| harsh | 100 | 10 | sac:residual_jpf@200x50/seed1 | 96 | +2.24 [+1.44, +3.09] | -8 [-16, -1] | 21 |
| harsh | 100 | 10 | base:residual_jpf@200x50/seed1 | 96 | -0.33 [-1.08, +0.41] | -11 [-20, -3] | 47 |
| harsh | 200 | 50 | sac:residual_jpf@200x50/seed0 | 96 | +0.42 [+0.04, +0.82] | -8 [-19, +2] | 40 |
| harsh | 200 | 50 | base:residual_jpf@200x50/seed0 | 96 | +0.47 [+0.05, +0.88] | -10 [-20, -1] | 36 |
| harsh | 200 | 50 | sac:residual_jpf@200x50/seed1 | 96 | +1.37 [+0.87, +1.86] | -18 [-27, -8] | 23 |
| harsh | 200 | 50 | base:residual_jpf@200x50/seed1 | 96 | +0.47 [+0.05, +0.88] | -10 [-20, -1] | 36 |
| harsh | 300 | 25 | sac:residual_jpf@200x50/seed0 | 96 | +3.68 [+3.09, +4.26] | -19 [-28, -10] | 7 |
| harsh | 300 | 25 | base:residual_jpf@200x50/seed0 | 96 | -0.04 [-0.36, +0.28] | +7 [-3, +18] | 52 |
| harsh | 300 | 25 | sac:residual_jpf@200x50/seed1 | 96 | +3.29 [+2.72, +3.85] | -18 [-26, -9] | 7 |
| harsh | 300 | 25 | base:residual_jpf@200x50/seed1 | 96 | -0.04 [-0.36, +0.28] | +7 [-3, +18] | 52 |


## Full tables


### harsh

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | harsh | 100 | 10 | env:jpf | 9.42 | 39.68 | 17 | [9, 25] | 12 % | 32 % | 20 % | 36 % | 44 % | 56 | 2.7 | 2.3 | 4658 |
| 5.5 ms | harsh | 100 | 10 | sac:residual_jpf@200x50/seed0 | 11.13 | 35.07 | 1 | [0, 3] | 11 % | 29 % | 21 % | 27 % | 52 % | 56 | 2.8 | 2.4 | 3098 |
| 5.5 ms | harsh | 100 | 10 | **base:residual_jpf@200x50/seed0** | 9.09 | 35.40 | 5 | [1, 10] | 11 % | 29 % | 14 % | 37 % | 49 % | 61 | 2.8 | 2.4 | 3123 |
| 5.5 ms | harsh | 100 | 10 | sac:residual_jpf@200x50/seed1 | 11.65 | 37.84 | 8 | [3, 15] | 9 % | 28 % | 20 % | 30 % | 50 % | 56 | 2.8 | 2.4 | 3124 |
| 5.5 ms | harsh | 100 | 10 | base:residual_jpf@200x50/seed1 | 9.09 | 35.40 | 5 | [1, 10] | 11 % | 29 % | 14 % | 37 % | 49 % | 61 | 2.8 | 2.4 | 3123 |
| 5.5 ms | harsh | 200 | 50 | **env:jpf** | 3.94 | 13.19 | 30 | [22, 40] | 9 % | 35 % | 11 % | 39 % | 49 % | 67 | 5.2 | 4.9 | 14339 |
| 5.5 ms | harsh | 200 | 50 | sac:residual_jpf@200x50/seed0 | 4.36 | 14.11 | 22 | [14, 30] | 7 % | 32 % | 14 % | 24 % | 62 % | 67 | 5.2 | 4.9 | 13363 |
| 5.5 ms | harsh | 200 | 50 | base:residual_jpf@200x50/seed0 | 4.40 | 12.69 | 20 | [12, 28] | 6 % | 34 % | 12 % | 46 % | 42 % | 68 | 5.2 | 4.9 | 13368 |
| 5.5 ms | harsh | 200 | 50 | sac:residual_jpf@200x50/seed1 | 5.30 | 13.69 | 12 | [6, 20] | 5 % | 28 % | 14 % | 33 % | 54 % | 67 | 5.2 | 4.9 | 13337 |
| 5.5 ms | harsh | 200 | 50 | base:residual_jpf@200x50/seed1 | 4.40 | 12.69 | 20 | [12, 28] | 6 % | 34 % | 12 % | 46 % | 42 % | 68 | 5.2 | 4.9 | 13368 |
| 5.5 ms | harsh | 300 | 25 | env:jpf | 2.97 | 10.14 | 24 | [16, 32] | 8 % | 42 % | 11 % | 54 % | 35 % | 76 | 8.4 | 8.3 | 32596 |
| 5.5 ms | harsh | 300 | 25 | sac:residual_jpf@200x50/seed0 | 6.64 | 13.91 | 5 | [1, 10] | 4 % | 18 % | 31 % | 25 % | 44 % | 58 | 8.4 | 8.4 | 31940 |
| 5.5 ms | harsh | 300 | 25 | **base:residual_jpf@200x50/seed0** | 2.92 | 10.20 | 31 | [23, 42] | 9 % | 33 % | 16 % | 48 % | 36 % | 73 | 8.4 | 8.4 | 31906 |
| 5.5 ms | harsh | 300 | 25 | sac:residual_jpf@200x50/seed1 | 6.25 | 14.35 | 6 | [2, 11] | 3 % | 19 % | 31 % | 27 % | 42 % | 58 | 8.4 | 8.5 | 31946 |
| 5.5 ms | harsh | 300 | 25 | base:residual_jpf@200x50/seed1 | 2.92 | 10.20 | 31 | [23, 42] | 9 % | 33 % | 16 % | 48 % | 36 % | 73 | 8.4 | 8.4 | 31906 |
