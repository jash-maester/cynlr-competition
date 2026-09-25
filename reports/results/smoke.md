# Evaluation `smoke` (2026-09-25)

Methods: echo, lead, hedge, oracle, sac:runs/sanity4_nominal_s200z50_seed0_5f04bc · profiles: nominal · cells (speed, size): (200, 50), (100, 10) · 32 paths per cell · eval seed 100000 (+ cell index; common random numbers per cell) · command clock 5.5 ms · checkpoint `latest.pt` · 233 s on 2 worker(s).

Metric: the app's Error % per path (flagged UI ticks / ticks, the twin's own counter); pass = Error % < 1 %; 95 % CI = percentile bootstrap over paths.  Classical names run through the classical grid evaluator (client-side in-flight guard, as `reports/classical.md`); `env:`, `oracle`, `sac:` and `base:` rows run inside `ChaseEnv` (one command per clock slot, no guard); `base:` = the SAC run's base controller alone in that env (a = 0).  Error budget columns as in `reports/classical.md`: `junction ±5` / `transient ±20` = share of flagged ticks near a path boundary; misses split into `timing` / `forecast` / `dither/clip`; `H` = forecast horizon, `d̂` / `d` = estimated / true send→apply delay (ms), `skip` = sends withheld by the guard.

## Headline

Profile **nominal**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:sanity4 | base:sanity4 | oracle |
|---|---|---|---|---|---|
| 100 | 10 | **lead** 9.61 (0) | 12.92 (0) | 9.63 (0) | 0.00 (100) |
| 200 | 50 | **lead** 1.99 (22) | 2.08 (9) | 2.15 (12) | 0.00 (100) |


## Paired differences

Baseline: **lead** (paired over path index; negative Δ mean / positive Δ pass = better).

| profile | speed | size | method | n | Δ mean % [95 % CI] | Δ pass % [95 % CI] | win % |
|---|---|---|---|---|---|---|---|
| nominal | 100 | 10 | echo | 32 | +58.39 [+52.83, +63.71] | +0 [+0, +0] | 0 |
| nominal | 100 | 10 | hedge | 32 | +2.79 [+0.44, +5.07] | +0 [+0, +0] | 34 |
| nominal | 100 | 10 | oracle | 32 | -9.61 [-11.68, -7.61] | +100 [+100, +100] | 100 |
| nominal | 100 | 10 | sac:sanity4/seed0 | 32 | +3.31 [+1.61, +5.05] | +0 [+0, +0] | 28 |
| nominal | 100 | 10 | base:sanity4/seed0 | 32 | +0.02 [-0.72, +0.81] | +0 [+0, +0] | 44 |
| nominal | 200 | 50 | echo | 32 | +39.69 [+33.04, +46.21] | -19 [-34, -3] | 3 |
| nominal | 200 | 50 | hedge | 32 | +0.30 [-0.62, +1.36] | +16 [-3, +34] | 56 |
| nominal | 200 | 50 | oracle | 32 | -1.99 [-2.32, -1.64] | +78 [+62, +91] | 97 |
| nominal | 200 | 50 | sac:sanity4/seed0 | 32 | +0.09 [-0.44, +0.59] | -12 [-31, +6] | 50 |
| nominal | 200 | 50 | base:sanity4/seed0 | 32 | +0.16 [-0.30, +0.63] | -9 [-28, +9] | 38 |


## Full tables


### nominal

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | nominal | 100 | 10 | echo | 67.99 | 90.76 | 0 | [0, 0] | 3 % | 14 % | 7 % | 93 % | 0 % | nan | nan | 0.1 | 258 |
| 5.5 ms | nominal | 100 | 10 | lead | 9.61 | 19.92 | 0 | [0, 0] | 7 % | 45 % | 16 % | 84 % | 0 % | 66 | 0.6 | 0.1 | 3 |
| 5.5 ms | nominal | 100 | 10 | hedge | 12.40 | 29.95 | 0 | [0, 0] | 6 % | 33 % | 16 % | 84 % | 0 % | 61 | nan | 0.1 | 36 |
| 5.5 ms | nominal | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.3 | 0 |
| 5.5 ms | nominal | 100 | 10 | sac:sanity4/seed0 | 12.92 | 28.61 | 0 | [0, 0] | 7 % | 35 % | 22 % | 53 % | 25 % | 66 | 0.7 | 0.3 | 0 |
| 5.5 ms | nominal | 100 | 10 | base:sanity4/seed0 | 9.63 | 18.76 | 0 | [0, 0] | 7 % | 42 % | 18 % | 82 % | 0 % | 66 | 0.6 | 0.3 | 0 |
| 5.5 ms | nominal | 200 | 50 | echo | 41.68 | 67.30 | 3 | [0, 9] | 2 % | 8 % | 16 % | 84 % | 0 % | nan | nan | 0.1 | 452 |
| 5.5 ms | nominal | 200 | 50 | lead | 1.99 | 3.25 | 22 | [9, 38] | 5 % | 86 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | nominal | 200 | 50 | hedge | 2.28 | 7.69 | 38 | [22, 56] | 14 % | 62 % | 11 % | 89 % | 0 % | 61 | nan | 0.1 | 165 |
| 5.5 ms | nominal | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 0 |
| 5.5 ms | nominal | 200 | 50 | sac:sanity4/seed0 | 2.08 | 3.49 | 9 | [0, 19] | 4 % | 85 % | 8 % | 83 % | 9 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | nominal | 200 | 50 | base:sanity4/seed0 | 2.15 | 3.57 | 12 | [3, 25] | 4 % | 86 % | 6 % | 94 % | 0 % | 66 | 0.6 | 0.1 | 0 |
