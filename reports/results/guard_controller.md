# Evaluation `guard_controller` (2026-09-25)

Methods: env:jpf, sac:runs/residual_jpf_pmix_smix_seed0_5ddc9d,runs/residual_jpf_pmix_smix_seed1_fd20f5 · profiles: harsh · cells (speed, size): (200, 50), (100, 10), (300, 25) · 96 paths per cell · eval seed 100000 (+ cell index; common random numbers per cell) · command clock 5.5 ms · checkpoint `latest.pt` · 339 s on 4 worker(s).

Metric: the app's Error % per path (flagged UI ticks / ticks, the twin's own counter); pass = Error % < 1 %; 95 % CI = percentile bootstrap over paths.  Classical names run through the classical grid evaluator (client-side in-flight guard, as `reports/classical.md`); `env:`, `oracle`, `sac:` and `base:` rows run inside `ChaseEnv` (one command per clock slot unless ChaseEnv's client-side in-flight guard (AckGuard, max_inflight 1, min_send 5 ms; the controller's own in-flight count when it has one) withholds it — `skip` = withheld slots); `base:` = the SAC run's base controller alone in that env (a = 0); SAC labels are `sac:<tag>@<train speed>x<train size>/seed<k>`.  Error budget columns as in `reports/classical.md`: `junction ±5` / `transient ±20` = share of flagged ticks near a path boundary; misses split into `timing` / `forecast` / `dither/clip`; `H` = forecast horizon, `d̂` / `d` = estimated / true send→apply delay (ms), `skip` = sends withheld by the guard.

## Headline

Profile **harsh**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_jpf@200x50 | base:residual_jpf@200x50 | env:jpf |
|---|---|---|---|---|---|
| 100 | 10 | - | 10.42 ± 0.15 (3 ± 2) [2 seeds] | 9.38 ± 0.00 (6 ± 0) [2 seeds] | 9.42 (17) |
| 200 | 50 | - | 4.33 ± 0.07 (16 ± 3) [2 seeds] | 4.10 ± 0.00 (34 ± 0) [2 seeds] | 3.94 (30) |
| 300 | 25 | - | 6.32 ± 0.90 (6 ± 4) [2 seeds] | 3.10 ± 0.00 (19 ± 0) [2 seeds] | 2.97 (24) |


## Paired differences

Baseline: **env:jpf** (paired over path index; negative Δ mean / positive Δ pass = better).

| profile | speed | size | method | n | Δ mean % [95 % CI] | Δ pass % [95 % CI] | win % |
|---|---|---|---|---|---|---|---|
| harsh | 100 | 10 | sac:residual_jpf@200x50/seed0 | 96 | +0.86 [+0.07, +1.66] | -16 [-23, -8] | 33 |
| harsh | 100 | 10 | base:residual_jpf@200x50/seed0 | 96 | -0.04 [-0.88, +0.77] | -10 [-19, -2] | 45 |
| harsh | 100 | 10 | sac:residual_jpf@200x50/seed1 | 96 | +1.16 [+0.45, +1.92] | -11 [-20, -3] | 33 |
| harsh | 100 | 10 | base:residual_jpf@200x50/seed1 | 96 | -0.04 [-0.88, +0.77] | -10 [-19, -2] | 45 |
| harsh | 200 | 50 | sac:residual_jpf@200x50/seed0 | 96 | +0.33 [-0.08, +0.72] | -11 [-20, -3] | 32 |
| harsh | 200 | 50 | base:residual_jpf@200x50/seed0 | 96 | +0.16 [-0.26, +0.63] | +4 [-5, +14] | 42 |
| harsh | 200 | 50 | sac:residual_jpf@200x50/seed1 | 96 | +0.46 [+0.04, +0.86] | -17 [-26, -7] | 32 |
| harsh | 200 | 50 | base:residual_jpf@200x50/seed1 | 96 | +0.16 [-0.26, +0.63] | +4 [-5, +14] | 42 |
| harsh | 300 | 25 | sac:residual_jpf@200x50/seed0 | 96 | +2.45 [+1.91, +3.05] | -14 [-24, -4] | 16 |
| harsh | 300 | 25 | base:residual_jpf@200x50/seed0 | 96 | +0.14 [-0.11, +0.38] | -5 [-15, +4] | 41 |
| harsh | 300 | 25 | sac:residual_jpf@200x50/seed1 | 96 | +4.25 [+3.62, +4.88] | -22 [-30, -15] | 2 |
| harsh | 300 | 25 | base:residual_jpf@200x50/seed1 | 96 | +0.14 [-0.11, +0.38] | -5 [-15, +4] | 41 |


## Full tables


### harsh

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | harsh | 100 | 10 | env:jpf | 9.42 | 39.68 | 17 | [9, 25] | 12 % | 32 % | 20 % | 36 % | 44 % | 56 | 2.7 | 2.3 | 4658 |
| 5.5 ms | harsh | 100 | 10 | sac:residual_jpf@200x50/seed0 | 10.27 | 38.09 | 1 | [0, 3] | 10 % | 30 % | 19 % | 26 % | 54 % | 61 | 2.7 | 2.4 | 3265 |
| 5.5 ms | harsh | 100 | 10 | **base:residual_jpf@200x50/seed0** | 9.38 | 37.42 | 6 | [2, 11] | 11 % | 30 % | 14 % | 39 % | 47 % | 61 | 2.7 | 2.4 | 3262 |
| 5.5 ms | harsh | 100 | 10 | sac:residual_jpf@200x50/seed1 | 10.57 | 38.09 | 5 | [1, 10] | 11 % | 30 % | 21 % | 25 % | 53 % | 57 | 2.8 | 2.4 | 3119 |
| 5.5 ms | harsh | 100 | 10 | base:residual_jpf@200x50/seed1 | 9.38 | 37.42 | 6 | [2, 11] | 11 % | 30 % | 14 % | 39 % | 47 % | 61 | 2.7 | 2.4 | 3262 |
| 5.5 ms | harsh | 200 | 50 | **env:jpf** | 3.94 | 13.19 | 30 | [22, 40] | 9 % | 35 % | 11 % | 39 % | 49 % | 67 | 5.2 | 4.9 | 14339 |
| 5.5 ms | harsh | 200 | 50 | sac:residual_jpf@200x50/seed0 | 4.26 | 13.11 | 19 | [11, 27] | 8 % | 32 % | 14 % | 17 % | 68 % | 66 | 5.2 | 4.8 | 13824 |
| 5.5 ms | harsh | 200 | 50 | base:residual_jpf@200x50/seed0 | 4.10 | 13.61 | 34 | [25, 44] | 6 % | 29 % | 11 % | 41 % | 49 % | 67 | 5.1 | 4.8 | 14079 |
| 5.5 ms | harsh | 200 | 50 | sac:residual_jpf@200x50/seed1 | 4.40 | 12.86 | 14 | [7, 21] | 7 % | 31 % | 15 % | 21 % | 63 % | 67 | 5.1 | 4.8 | 13779 |
| 5.5 ms | harsh | 200 | 50 | base:residual_jpf@200x50/seed1 | 4.10 | 13.61 | 34 | [25, 44] | 6 % | 29 % | 11 % | 41 % | 49 % | 67 | 5.1 | 4.8 | 14079 |
| 5.5 ms | harsh | 300 | 25 | **env:jpf** | 2.97 | 10.14 | 24 | [16, 32] | 8 % | 42 % | 11 % | 54 % | 35 % | 76 | 8.4 | 8.3 | 32596 |
| 5.5 ms | harsh | 300 | 25 | sac:residual_jpf@200x50/seed0 | 5.42 | 16.64 | 10 | [5, 17] | 4 % | 20 % | 28 % | 29 % | 43 % | 57 | 8.3 | 8.3 | 31972 |
| 5.5 ms | harsh | 300 | 25 | base:residual_jpf@200x50/seed0 | 3.10 | 11.01 | 19 | [11, 27] | 8 % | 41 % | 11 % | 55 % | 34 % | 75 | 8.3 | 8.3 | 32026 |
| 5.5 ms | harsh | 300 | 25 | sac:residual_jpf@200x50/seed1 | 7.22 | 16.39 | 2 | [0, 5] | 3 % | 16 % | 30 % | 28 % | 42 % | 56 | 8.3 | 8.3 | 32058 |
| 5.5 ms | harsh | 300 | 25 | base:residual_jpf@200x50/seed1 | 3.10 | 11.01 | 19 | [11, 27] | 8 % | 41 % | 11 % | 55 % | 34 % | 75 | 8.3 | 8.3 | 32026 |
