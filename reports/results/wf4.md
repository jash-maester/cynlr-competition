# Evaluation `wf4` (2026-09-25)

Methods: lead, abg, hedge, oracle, sac:runs/residual_lead_nominal_s200z50_seed0_0f5420,runs/residual_lead_nominal_s200z50_seed1_2f8fd1,runs/residual_lead_nominal_s200z50_seed2_f802c1, sac:runs/residual_lead_nominal_s100z10_seed0_ab3d96, sac:runs/pure_nominal_s200z50_seed0_aca72e · profiles: nominal, harsh · cells (speed, size): (200, 50), (100, 10), (300, 25) · 96 paths per cell · eval seed 100000 (+ cell index; common random numbers per cell) · command clock 5.5 ms · checkpoint `latest.pt` · 4519 s on 2 worker(s).

Metric: the app's Error % per path (flagged UI ticks / ticks, the twin's own counter); pass = Error % < 1 %; 95 % CI = percentile bootstrap over paths.  Classical names run through the classical grid evaluator (client-side in-flight guard, as `reports/classical.md`); `env:`, `oracle`, `sac:` and `base:` rows run inside `ChaseEnv` (one command per clock slot, no guard); `base:` = the SAC run's base controller alone in that env (a = 0).  Error budget columns as in `reports/classical.md`: `junction ±5` / `transient ±20` = share of flagged ticks near a path boundary; misses split into `timing` / `forecast` / `dither/clip`; `H` = forecast horizon, `d̂` / `d` = estimated / true send→apply delay (ms), `skip` = sends withheld by the guard.


> **Caveats (added by the orchestrator, 13:05):**
> 1. **Harsh rows for SAC / base / oracle are invalid.** `ChaseEnv` has no in-flight guard; harsh `rx_apply_floor` (5–8 ms)
>    exceeds the 5.5 ms command clock, so commands queue without bound (even the oracle scores 98.5 %). Classical-grid rows
>    use the AckGuard and are valid. Fix + re-evaluation: see `reports/results/wf4b.md`.
> 2. **The (100,10)-trained residual run is missing**: its group label collided with the three (200,50) seeds and it was
>    dropped. The `sac:residual_lead` rows at (100,10) and (300,25) are the (200,50) policies evaluated **off-cell**.
> 3. Nominal rows at (200,50) are valid: residual 1.47 ± 0.06 % (3 seeds) vs its base 1.81 % and best classical 1.74 %;
>    pure SAC 1.28 % (1 seed).

## Headline

Profile **nominal**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_lead | base:residual_lead | sac:pure | base:pure | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **lead** 9.71 (3) | 12.40 ± 0.50 (1 ± 0) [3 seeds] | 9.62 ± 0.00 (2 ± 0) [3 seeds] | 19.89 (2) | 66.00 (0) | 0.00 (100) |
| 200 | 50 | **lead** 1.74 (28) | 1.47 ± 0.06 (31 ± 2) [3 seeds] | 1.81 ± 0.00 (23 ± 0) [3 seeds] | 1.28 (36) | 37.20 (4) | 0.00 (100) |
| 300 | 25 | **abg** 1.39 (31) | 1.54 ± 0.03 (28 ± 1) [3 seeds] | 1.64 ± 0.00 (27 ± 0) [3 seeds] | 2.10 (33) | 41.78 (0) | 0.00 (100) |

Profile **harsh**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_lead | base:residual_lead | sac:pure | base:pure | oracle |
|---|---|---|---|---|---|---|---|
| 100 | 10 | **lead** 4.96 (7) | 97.74 ± 0.02 (0 ± 0) [3 seeds] | 97.41 ± 0.00 (0 ± 0) [3 seeds] | 98.56 (0) | 99.23 (0) | 98.51 (0) |
| 200 | 50 | **lead** 2.31 (22) | 98.77 ± 0.04 (0 ± 0) [3 seeds] | 98.64 ± 0.00 (0 ± 0) [3 seeds] | 99.24 (0) | 99.45 (0) | 99.34 (0) |
| 300 | 25 | **lead** 2.14 (24) | 99.37 ± 0.01 (0 ± 0) [3 seeds] | 99.44 ± 0.00 (0 ± 0) [3 seeds] | 99.52 (0) | 99.59 (0) | 99.55 (0) |


## Paired differences

Baseline: **lead** (paired over path index; negative Δ mean / positive Δ pass = better).

| profile | speed | size | method | n | Δ mean % [95 % CI] | Δ pass % [95 % CI] | win % |
|---|---|---|---|---|---|---|---|
| nominal | 100 | 10 | abg | 96 | +9.40 [+7.74, +11.08] | -2 [-5, +0] | 4 |
| nominal | 100 | 10 | hedge | 96 | +2.64 [+1.42, +3.88] | +0 [-4, +4] | 34 |
| nominal | 100 | 10 | oracle | 96 | -9.71 [-10.99, -8.54] | +97 [+93, +100] | 97 |
| nominal | 100 | 10 | sac:residual_lead/seed0 | 96 | +3.37 [+2.40, +4.38] | -2 [-6, +2] | 26 |
| nominal | 100 | 10 | base:residual_lead/seed0 | 96 | -0.10 [-0.59, +0.44] | -1 [-3, +0] | 48 |
| nominal | 100 | 10 | sac:residual_lead/seed1 | 96 | +2.50 [+1.62, +3.44] | -2 [-6, +2] | 33 |
| nominal | 100 | 10 | base:residual_lead/seed1 | 96 | -0.10 [-0.59, +0.44] | -1 [-3, +0] | 48 |
| nominal | 100 | 10 | sac:residual_lead/seed2 | 96 | +2.18 [+1.38, +2.99] | -2 [-5, +0] | 24 |
| nominal | 100 | 10 | base:residual_lead/seed2 | 96 | -0.10 [-0.59, +0.44] | -1 [-3, +0] | 48 |
| nominal | 100 | 10 | sac:pure/seed0 | 96 | +10.18 [+8.40, +12.06] | -1 [-4, +2] | 10 |
| nominal | 100 | 10 | base:pure/seed0 | 96 | +56.29 [+52.60, +59.66] | -3 [-7, +0] | 1 |
| nominal | 200 | 50 | abg | 96 | +0.18 [+0.01, +0.36] | -2 [-10, +6] | 33 |
| nominal | 200 | 50 | hedge | 96 | +0.20 [-0.29, +0.71] | +19 [+7, +30] | 56 |
| nominal | 200 | 50 | oracle | 96 | -1.74 [-1.96, -1.53] | +72 [+62, +80] | 93 |
| nominal | 200 | 50 | sac:residual_lead/seed0 | 96 | -0.21 [-0.44, +0.01] | +1 [-9, +11] | 53 |
| nominal | 200 | 50 | base:residual_lead/seed0 | 96 | +0.07 [-0.19, +0.31] | -5 [-16, +5] | 44 |
| nominal | 200 | 50 | sac:residual_lead/seed1 | 96 | -0.35 [-0.58, -0.12] | +6 [-4, +17] | 60 |
| nominal | 200 | 50 | base:residual_lead/seed1 | 96 | +0.07 [-0.19, +0.31] | -5 [-16, +5] | 44 |
| nominal | 200 | 50 | sac:residual_lead/seed2 | 96 | -0.25 [-0.49, -0.02] | +2 [-8, +14] | 56 |
| nominal | 200 | 50 | base:residual_lead/seed2 | 96 | +0.07 [-0.19, +0.31] | -5 [-16, +5] | 44 |
| nominal | 200 | 50 | sac:pure/seed0 | 96 | -0.46 [-0.69, -0.26] | +8 [-1, +19] | 57 |
| nominal | 200 | 50 | base:pure/seed0 | 96 | +35.45 [+31.23, +39.24] | -24 [-33, -15] | 4 |
| nominal | 300 | 25 | abg | 96 | -0.03 [-0.18, +0.11] | +1 [-11, +14] | 48 |
| nominal | 300 | 25 | hedge | 96 | +1.45 [+0.85, +2.12] | +4 [-9, +17] | 42 |
| nominal | 300 | 25 | oracle | 96 | -1.42 [-1.58, -1.26] | +70 [+60, +79] | 96 |
| nominal | 300 | 25 | sac:residual_lead/seed0 | 96 | +0.08 [-0.11, +0.29] | -1 [-14, +10] | 43 |
| nominal | 300 | 25 | base:residual_lead/seed0 | 96 | +0.22 [+0.03, +0.42] | -3 [-15, +8] | 30 |
| nominal | 300 | 25 | sac:residual_lead/seed1 | 96 | +0.14 [-0.06, +0.35] | -2 [-14, +9] | 40 |
| nominal | 300 | 25 | base:residual_lead/seed1 | 96 | +0.22 [+0.03, +0.42] | -3 [-15, +8] | 30 |
| nominal | 300 | 25 | sac:residual_lead/seed2 | 96 | +0.14 [-0.05, +0.34] | -4 [-15, +6] | 38 |
| nominal | 300 | 25 | base:residual_lead/seed2 | 96 | +0.22 [+0.03, +0.42] | -3 [-15, +8] | 30 |
| nominal | 300 | 25 | sac:pure/seed0 | 96 | +0.67 [+0.21, +1.25] | +3 [-9, +15] | 42 |
| nominal | 300 | 25 | base:pure/seed0 | 96 | +40.36 [+36.77, +44.04] | -30 [-40, -21] | 0 |
| harsh | 100 | 10 | abg | 96 | +6.40 [+5.01, +7.94] | -5 [-10, -1] | 20 |
| harsh | 100 | 10 | hedge | 96 | +19.34 [+17.72, +21.01] | -7 [-12, -3] | 0 |
| harsh | 100 | 10 | oracle | 96 | +93.55 [+92.26, +94.59] | -7 [-12, -3] | 0 |
| harsh | 100 | 10 | sac:residual_lead/seed0 | 96 | +92.76 [+90.76, +94.31] | -7 [-12, -3] | 0 |
| harsh | 100 | 10 | base:residual_lead/seed0 | 96 | +92.45 [+90.25, +94.16] | -7 [-12, -3] | 0 |
| harsh | 100 | 10 | sac:residual_lead/seed1 | 96 | +92.81 [+90.80, +94.38] | -7 [-12, -3] | 0 |
| harsh | 100 | 10 | base:residual_lead/seed1 | 96 | +92.45 [+90.25, +94.16] | -7 [-12, -3] | 0 |
| harsh | 100 | 10 | sac:residual_lead/seed2 | 96 | +92.78 [+90.76, +94.35] | -7 [-12, -3] | 0 |
| harsh | 100 | 10 | base:residual_lead/seed2 | 96 | +92.45 [+90.25, +94.16] | -7 [-12, -3] | 0 |
| harsh | 100 | 10 | sac:pure/seed0 | 96 | +93.60 [+92.75, +94.40] | -7 [-12, -3] | 0 |
| harsh | 100 | 10 | base:pure/seed0 | 96 | +94.27 [+93.62, +94.96] | -7 [-12, -3] | 0 |
| harsh | 200 | 50 | abg | 96 | +0.82 [+0.33, +1.30] | +5 [-2, +13] | 38 |
| harsh | 200 | 50 | hedge | 96 | +10.53 [+7.79, +13.88] | -21 [-29, -14] | 0 |
| harsh | 200 | 50 | oracle | 96 | +97.03 [+96.65, +97.40] | -22 [-30, -14] | 0 |
| harsh | 200 | 50 | sac:residual_lead/seed0 | 96 | +96.46 [+95.42, +97.16] | -22 [-30, -14] | 0 |
| harsh | 200 | 50 | base:residual_lead/seed0 | 96 | +96.33 [+95.15, +97.10] | -22 [-30, -14] | 0 |
| harsh | 200 | 50 | sac:residual_lead/seed1 | 96 | +96.40 [+95.31, +97.14] | -22 [-30, -14] | 0 |
| harsh | 200 | 50 | base:residual_lead/seed1 | 96 | +96.33 [+95.15, +97.10] | -22 [-30, -14] | 0 |
| harsh | 200 | 50 | sac:residual_lead/seed2 | 96 | +96.51 [+95.59, +97.16] | -22 [-30, -14] | 0 |
| harsh | 200 | 50 | base:residual_lead/seed2 | 96 | +96.33 [+95.15, +97.10] | -22 [-30, -14] | 0 |
| harsh | 200 | 50 | sac:pure/seed0 | 96 | +96.93 [+96.36, +97.42] | -22 [-30, -14] | 0 |
| harsh | 200 | 50 | base:pure/seed0 | 96 | +97.14 [+96.77, +97.51] | -22 [-30, -14] | 0 |
| harsh | 300 | 25 | abg | 96 | +0.18 [-0.16, +0.54] | -2 [-11, +7] | 45 |
| harsh | 300 | 25 | hedge | 96 | +13.25 [+10.27, +16.77] | -24 [-32, -16] | 1 |
| harsh | 300 | 25 | oracle | 96 | +97.40 [+96.96, +97.82] | -24 [-32, -16] | 0 |
| harsh | 300 | 25 | sac:residual_lead/seed0 | 96 | +97.23 [+96.78, +97.63] | -24 [-32, -16] | 0 |
| harsh | 300 | 25 | base:residual_lead/seed0 | 96 | +97.29 [+96.88, +97.67] | -24 [-32, -16] | 0 |
| harsh | 300 | 25 | sac:residual_lead/seed1 | 96 | +97.22 [+96.78, +97.60] | -24 [-32, -16] | 0 |
| harsh | 300 | 25 | base:residual_lead/seed1 | 96 | +97.29 [+96.88, +97.67] | -24 [-32, -16] | 0 |
| harsh | 300 | 25 | sac:residual_lead/seed2 | 96 | +97.23 [+96.79, +97.62] | -24 [-32, -16] | 0 |
| harsh | 300 | 25 | base:residual_lead/seed2 | 96 | +97.29 [+96.88, +97.67] | -24 [-32, -16] | 0 |
| harsh | 300 | 25 | sac:pure/seed0 | 96 | +97.38 [+96.97, +97.75] | -24 [-32, -16] | 0 |
| harsh | 300 | 25 | base:pure/seed0 | 96 | +97.45 [+97.03, +97.84] | -24 [-32, -16] | 0 |


## Full tables


### nominal

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | nominal | 100 | 10 | lead | 9.71 | 20.47 | 3 | [0, 7] | 7 % | 45 % | 18 % | 82 % | 0 % | 66 | 0.6 | 0.1 | 3 |
| 5.5 ms | nominal | 100 | 10 | abg | 19.12 | 41.11 | 1 | [0, 3] | 4 % | 25 % | 17 % | 83 % | 0 % | 65 | 0.6 | 0.1 | 3 |
| 5.5 ms | nominal | 100 | 10 | hedge | 12.35 | 28.69 | 3 | [0, 7] | 7 % | 35 % | 16 % | 84 % | 0 % | 62 | nan | 0.1 | 89 |
| 5.5 ms | nominal | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.3 | 0 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_lead/seed0 | 13.09 | 30.03 | 1 | [0, 3] | 6 % | 32 % | 21 % | 54 % | 25 % | 66 | 0.7 | 0.3 | 0 |
| 5.5 ms | nominal | 100 | 10 | base:residual_lead/seed0 | 9.62 | 20.39 | 2 | [0, 5] | 7 % | 43 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.3 | 0 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_lead/seed1 | 12.21 | 26.51 | 1 | [0, 3] | 6 % | 34 % | 24 % | 54 % | 22 % | 66 | 0.7 | 0.3 | 0 |
| 5.5 ms | nominal | 100 | 10 | base:residual_lead/seed1 | 9.62 | 20.39 | 2 | [0, 5] | 7 % | 43 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.3 | 0 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_lead/seed2 | 11.90 | 26.26 | 1 | [0, 3] | 6 % | 35 % | 25 % | 54 % | 21 % | 66 | 0.7 | 0.3 | 0 |
| 5.5 ms | nominal | 100 | 10 | base:residual_lead/seed2 | 9.62 | 20.39 | 2 | [0, 5] | 7 % | 43 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.3 | 0 |
| 5.5 ms | nominal | 100 | 10 | sac:pure/seed0 | 19.89 | 44.55 | 2 | [0, 5] | 5 % | 25 % | 18 % | 82 % | 0 % | nan | nan | 0.3 | 0 |
| 5.5 ms | nominal | 100 | 10 | base:pure/seed0 | 66.00 | 89.35 | 0 | [0, 0] | 4 % | 14 % | 7 % | 93 % | 0 % | nan | nan | 0.3 | 0 |
| 5.5 ms | nominal | 200 | 50 | lead | 1.74 | 3.18 | 28 | [20, 38] | 5 % | 85 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | nominal | 200 | 50 | abg | 1.93 | 3.51 | 26 | [17, 35] | 4 % | 78 % | 10 % | 90 % | 0 % | 65 | 0.6 | 0.1 | 0 |
| 5.5 ms | nominal | 200 | 50 | hedge | 1.94 | 7.69 | 47 | [38, 56] | 13 % | 59 % | 11 % | 89 % | 0 % | 62 | nan | 0.1 | 600 |
| 5.5 ms | nominal | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.2 | 0 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_lead/seed0 | 1.53 | 3.01 | 29 | [21, 38] | 4 % | 85 % | 11 % | 83 % | 6 % | 66 | 0.6 | 0.2 | 0 |
| 5.5 ms | nominal | 200 | 50 | base:residual_lead/seed0 | 1.81 | 3.22 | 23 | [16, 32] | 4 % | 85 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.2 | 0 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_lead/seed1 | 1.40 | 2.84 | 34 | [25, 44] | 3 % | 86 % | 11 % | 84 % | 5 % | 66 | 0.6 | 0.2 | 0 |
| 5.5 ms | nominal | 200 | 50 | base:residual_lead/seed1 | 1.81 | 3.22 | 23 | [16, 32] | 4 % | 85 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.2 | 0 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_lead/seed2 | 1.49 | 3.05 | 30 | [22, 40] | 4 % | 85 % | 11 % | 82 % | 7 % | 66 | 0.6 | 0.2 | 0 |
| 5.5 ms | nominal | 200 | 50 | base:residual_lead/seed2 | 1.81 | 3.22 | 23 | [16, 32] | 4 % | 85 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.2 | 0 |
| 5.5 ms | nominal | 200 | 50 | sac:pure/seed0 | 1.28 | 2.55 | 36 | [27, 47] | 10 % | 93 % | 17 % | 83 % | 0 % | nan | nan | 0.2 | 0 |
| 5.5 ms | nominal | 200 | 50 | base:pure/seed0 | 37.20 | 68.56 | 4 | [1, 8] | 2 % | 9 % | 16 % | 84 % | 0 % | nan | nan | 0.2 | 0 |
| 5.5 ms | nominal | 300 | 25 | lead | 1.42 | 2.78 | 30 | [21, 40] | 5 % | 79 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 7 |
| 5.5 ms | nominal | 300 | 25 | abg | 1.39 | 2.92 | 31 | [22, 41] | 5 % | 79 % | 9 % | 91 % | 0 % | 65 | 0.6 | 0.1 | 6 |
| 5.5 ms | nominal | 300 | 25 | hedge | 2.88 | 7.77 | 34 | [25, 44] | 10 % | 41 % | 14 % | 86 % | 0 % | 62 | nan | 0.1 | 1296 |
| 5.5 ms | nominal | 300 | 25 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.2 | 0 |
| 5.5 ms | nominal | 300 | 25 | sac:residual_lead/seed0 | 1.50 | 3.20 | 29 | [20, 39] | 5 % | 68 % | 13 % | 79 % | 8 % | 66 | 0.6 | 0.2 | 0 |
| 5.5 ms | nominal | 300 | 25 | base:residual_lead/seed0 | 1.64 | 3.48 | 27 | [19, 36] | 5 % | 72 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.2 | 0 |
| 5.5 ms | nominal | 300 | 25 | sac:residual_lead/seed1 | 1.56 | 3.12 | 28 | [20, 38] | 6 % | 70 % | 12 % | 80 % | 8 % | 66 | 0.6 | 0.2 | 0 |
| 5.5 ms | nominal | 300 | 25 | base:residual_lead/seed1 | 1.64 | 3.48 | 27 | [19, 36] | 5 % | 72 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.2 | 0 |
| 5.5 ms | nominal | 300 | 25 | sac:residual_lead/seed2 | 1.56 | 3.45 | 26 | [18, 35] | 6 % | 70 % | 12 % | 78 % | 10 % | 66 | 0.6 | 0.2 | 0 |
| 5.5 ms | nominal | 300 | 25 | base:residual_lead/seed2 | 1.64 | 3.48 | 27 | [19, 36] | 5 % | 72 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.2 | 0 |
| 5.5 ms | nominal | 300 | 25 | sac:pure/seed0 | 2.10 | 7.32 | 33 | [25, 43] | 5 % | 50 % | 21 % | 79 % | 0 % | nan | nan | 0.2 | 0 |
| 5.5 ms | nominal | 300 | 25 | base:pure/seed0 | 41.78 | 76.06 | 0 | [0, 0] | 1 % | 5 % | 14 % | 86 % | 0 % | nan | nan | 0.2 | 0 |


### harsh

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | harsh | 100 | 10 | **lead** | 4.96 | 10.82 | 7 | [2, 12] | 19 % | 62 % | 21 % | 79 % | 0 % | 63 | 3.9 | 3.5 | 1648 |
| 5.5 ms | harsh | 100 | 10 | abg | 11.36 | 30.45 | 2 | [0, 5] | 8 % | 27 % | 24 % | 76 % | 0 % | 63 | 3.9 | 3.6 | 1648 |
| 5.5 ms | harsh | 100 | 10 | hedge | 24.30 | 38.26 | 0 | [0, 0] | 6 % | 22 % | 15 % | 85 % | 0 % | 54 | nan | 3.6 | 1685 |
| 5.5 ms | harsh | 100 | 10 | oracle | 98.51 | 100.00 | 0 | [0, 0] | 4 % | 14 % | 0 % | 100 % | 0 % | nan | nan | 1267.1 | 0 |
| 5.5 ms | harsh | 100 | 10 | sac:residual_lead/seed0 | 97.71 | 100.00 | 0 | [0, 0] | 4 % | 14 % | 0 % | 99 % | 1 % | 395 | 334.0 | 1267.1 | 0 |
| 5.5 ms | harsh | 100 | 10 | base:residual_lead/seed0 | 97.41 | 100.00 | 0 | [0, 0] | 4 % | 14 % | 0 % | 100 % | 0 % | 395 | 333.2 | 1267.1 | 0 |
| 5.5 ms | harsh | 100 | 10 | sac:residual_lead/seed1 | 97.76 | 100.00 | 0 | [0, 0] | 4 % | 14 % | 0 % | 99 % | 1 % | 395 | 334.0 | 1267.1 | 0 |
| 5.5 ms | harsh | 100 | 10 | base:residual_lead/seed1 | 97.41 | 100.00 | 0 | [0, 0] | 4 % | 14 % | 0 % | 100 % | 0 % | 395 | 333.2 | 1267.1 | 0 |
| 5.5 ms | harsh | 100 | 10 | sac:residual_lead/seed2 | 97.73 | 100.00 | 0 | [0, 0] | 4 % | 14 % | 0 % | 99 % | 1 % | 394 | 333.0 | 1267.1 | 0 |
| 5.5 ms | harsh | 100 | 10 | base:residual_lead/seed2 | 97.41 | 100.00 | 0 | [0, 0] | 4 % | 14 % | 0 % | 100 % | 0 % | 395 | 333.2 | 1267.1 | 0 |
| 5.5 ms | harsh | 100 | 10 | sac:pure/seed0 | 98.56 | 100.00 | 0 | [0, 0] | 4 % | 14 % | 0 % | 100 % | 0 % | nan | nan | 1267.1 | 0 |
| 5.5 ms | harsh | 100 | 10 | base:pure/seed0 | 99.23 | 100.00 | 0 | [0, 0] | 4 % | 14 % | 0 % | 100 % | 0 % | nan | nan | 1267.1 | 0 |
| 5.5 ms | harsh | 200 | 50 | **lead** | 2.31 | 5.28 | 22 | [14, 30] | 5 % | 65 % | 16 % | 84 % | 0 % | 71 | 5.8 | 5.5 | 12738 |
| 5.5 ms | harsh | 200 | 50 | abg | 3.13 | 8.75 | 27 | [19, 35] | 3 % | 46 % | 19 % | 81 % | 0 % | 71 | 5.8 | 5.5 | 12722 |
| 5.5 ms | harsh | 200 | 50 | hedge | 12.84 | 31.99 | 1 | [0, 3] | 3 % | 17 % | 8 % | 92 % | 0 % | 62 | nan | 5.3 | 13252 |
| 5.5 ms | harsh | 200 | 50 | oracle | 99.34 | 100.00 | 0 | [0, 0] | 2 % | 7 % | 0 % | 100 % | 0 % | nan | nan | 1403.4 | 0 |
| 5.5 ms | harsh | 200 | 50 | sac:residual_lead/seed0 | 98.77 | 100.00 | 0 | [0, 0] | 2 % | 7 % | 0 % | 100 % | 0 % | 374 | 308.5 | 1403.4 | 0 |
| 5.5 ms | harsh | 200 | 50 | base:residual_lead/seed0 | 98.64 | 100.00 | 0 | [0, 0] | 2 % | 7 % | 0 % | 100 % | 0 % | 393 | 327.6 | 1403.4 | 0 |
| 5.5 ms | harsh | 200 | 50 | sac:residual_lead/seed1 | 98.71 | 100.00 | 0 | [0, 0] | 2 % | 7 % | 0 % | 100 % | 0 % | 375 | 309.3 | 1403.4 | 0 |
| 5.5 ms | harsh | 200 | 50 | base:residual_lead/seed1 | 98.64 | 100.00 | 0 | [0, 0] | 2 % | 7 % | 0 % | 100 % | 0 % | 393 | 327.6 | 1403.4 | 0 |
| 5.5 ms | harsh | 200 | 50 | sac:residual_lead/seed2 | 98.82 | 100.00 | 0 | [0, 0] | 2 % | 7 % | 0 % | 99 % | 0 % | 378 | 312.1 | 1403.4 | 0 |
| 5.5 ms | harsh | 200 | 50 | base:residual_lead/seed2 | 98.64 | 100.00 | 0 | [0, 0] | 2 % | 7 % | 0 % | 100 % | 0 % | 393 | 327.6 | 1403.4 | 0 |
| 5.5 ms | harsh | 200 | 50 | sac:pure/seed0 | 99.24 | 100.00 | 0 | [0, 0] | 2 % | 7 % | 0 % | 100 % | 0 % | nan | nan | 1403.4 | 0 |
| 5.5 ms | harsh | 200 | 50 | base:pure/seed0 | 99.45 | 100.00 | 0 | [0, 0] | 2 % | 7 % | 0 % | 100 % | 0 % | nan | nan | 1403.4 | 0 |
| 5.5 ms | harsh | 300 | 25 | **lead** | 2.14 | 4.60 | 24 | [16, 32] | 9 % | 54 % | 19 % | 81 % | 0 % | 75 | 8.7 | 8.7 | 31669 |
| 5.5 ms | harsh | 300 | 25 | abg | 2.32 | 5.41 | 22 | [14, 30] | 7 % | 45 % | 17 % | 83 % | 0 % | 75 | 8.7 | 8.7 | 31840 |
| 5.5 ms | harsh | 300 | 25 | hedge | 15.39 | 44.65 | 0 | [0, 0] | 2 % | 12 % | 7 % | 93 % | 0 % | 54 | nan | 16.6 | 31828 |
| 5.5 ms | harsh | 300 | 25 | oracle | 99.55 | 100.00 | 0 | [0, 0] | 1 % | 4 % | 0 % | 100 % | 0 % | nan | nan | 1413.7 | 0 |
| 5.5 ms | harsh | 300 | 25 | sac:residual_lead/seed0 | 99.37 | 100.00 | 0 | [0, 0] | 1 % | 4 % | 0 % | 100 % | 0 % | 367 | 318.4 | 1413.7 | 0 |
| 5.5 ms | harsh | 300 | 25 | base:residual_lead/seed0 | 99.44 | 100.00 | 0 | [0, 0] | 1 % | 4 % | 0 % | 100 % | 0 % | 233 | 184.3 | 1413.7 | 0 |
| 5.5 ms | harsh | 300 | 25 | sac:residual_lead/seed1 | 99.36 | 100.00 | 0 | [0, 0] | 1 % | 4 % | 0 % | 100 % | 0 % | 367 | 318.4 | 1413.7 | 0 |
| 5.5 ms | harsh | 300 | 25 | base:residual_lead/seed1 | 99.44 | 100.00 | 0 | [0, 0] | 1 % | 4 % | 0 % | 100 % | 0 % | 233 | 184.3 | 1413.7 | 0 |
| 5.5 ms | harsh | 300 | 25 | sac:residual_lead/seed2 | 99.37 | 100.00 | 0 | [0, 0] | 1 % | 4 % | 0 % | 100 % | 0 % | 367 | 318.4 | 1413.7 | 0 |
| 5.5 ms | harsh | 300 | 25 | base:residual_lead/seed2 | 99.44 | 100.00 | 0 | [0, 0] | 1 % | 4 % | 0 % | 100 % | 0 % | 233 | 184.3 | 1413.7 | 0 |
| 5.5 ms | harsh | 300 | 25 | sac:pure/seed0 | 99.52 | 100.00 | 0 | [0, 0] | 1 % | 4 % | 0 % | 100 % | 0 % | nan | nan | 1413.7 | 0 |
| 5.5 ms | harsh | 300 | 25 | base:pure/seed0 | 99.59 | 100.00 | 0 | [0, 0] | 1 % | 4 % | 0 % | 100 % | 0 % | nan | nan | 1413.7 | 0 |
