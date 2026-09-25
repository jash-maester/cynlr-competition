# Evaluation `wf4b` (2026-09-25)

> **What changed vs `wf4`** (same methods minus `hedge`, same cells / paths / seeds / clock; classical grid rows are
> bit-identical to wf4):
> 1. **In-flight guard in `ChaseEnv` (bug 1).** Every env-route row (`oracle`, `sac:`, `base:`) now runs with the
>    deployed client's `AckGuard` (`inflight_guard`, default on with the 5.5 ms command clock; max_inflight 1,
>    min_send 5 ms). A withheld slot sends no 'P'; `skip` counts them. wf4 had no guard, so in `harsh` (RX floor
>    5–8 ms > 5.5 ms slots) the app's command queue grew without bound. **Harsh oracle: 98.5 / 99.3 / 99.6 % →
>    4.87 / 2.07 / 1.17 %** at (100,10) / (200,50) / (300,25) (pass 0 → 74 / 84 / 86 %). App backlog (ground
>    truth, monitoring only) max ≤ 2 for every guarded row except the ack-only rows oracle / pure (3) and one
>    residual seed at harsh (300,25) (5). In harsh the guard withholds 8 / 22 / 30 % of slots.
> 2. **Label collision fixed (bug 2).** SAC rows are `sac:<tag>@<train cell>/seed<k>`. The residual (100,10) run,
>    which wf4 dropped, is now its own group `sac:residual_lead@100x10`. wf4's `sac:residual_lead` (100,10) and
>    (300,25) columns were the (200,50) policies evaluated off-cell. That is still what `sac:residual_lead@200x50`
>    shows there.
> 3. **Nominal is essentially unchanged** (the guard withholds 0.2–3 % of slots): residual@200x50 at (200,50)
>    1.47 ± 0.06 → **1.50 ± 0.06 %** (3 seeds; its base 1.81 → 1.72 %), pure 1.28 → 1.30 %, oracle 0.00 %.
>    The best classical client there is lead at 1.74 %. New: **residual@100x10 at its own cell (100,10): 6.71 %**,
>    against lead's 9.71 % and its own base's 9.90 %. Paired against lead that is Δ −3.01 [−3.81, −2.25] points,
>    winning on 72 % of paths.
> 4. **Harsh SAC is out of distribution.** Every policy was trained unguarded on nominal. Every residual group is
>    worse than its own base in harsh: @200x50 is 5.29 ± 0.39 vs 4.40 % at (200,50), 7.36 ± 1.44 vs 3.10 % at
>    (300,25) and 12.80 vs 9.52 % at (100,10); @100x10 is 11.15 vs 9.52 % at its own cell. All of them are also worse than the grid lead (2.1–5.0 %). Pure SAC reaches
>    21–36 %. These are the honest guarded numbers; retraining with the guard (optionally with `guard_obs: true`)
>    is the fix.
> 5. `base:` rows are now counted by the AckGuard's acknowledgements. In residual mode the command sent is not the
>    base's own, so the guard does not use the base's estimator. For that reason they differ slightly from
>    `env:lead` (controller mode, which uses its own estimator, as `run_live` does).

Methods: lead, abg, oracle, sac:runs/residual_lead_nominal_s200z50_seed0_0f5420,runs/residual_lead_nominal_s200z50_seed1_2f8fd1,runs/residual_lead_nominal_s200z50_seed2_f802c1, sac:runs/residual_lead_nominal_s100z10_seed0_ab3d96, sac:runs/pure_nominal_s200z50_seed0_aca72e · profiles: nominal, harsh · cells (speed, size): (200, 50), (100, 10), (300, 25) · 96 paths per cell · eval seed 100000 (+ cell index; common random numbers per cell) · command clock 5.5 ms · checkpoint `latest.pt` · 2266 s on 2 worker(s).

Metric: the app's Error % per path (flagged UI ticks / ticks, the twin's own counter); pass = Error % < 1 %; 95 % CI = percentile bootstrap over paths.  Classical names run through the classical grid evaluator (client-side in-flight guard, as `reports/classical.md`); `env:`, `oracle`, `sac:` and `base:` rows run inside `ChaseEnv` (one command per clock slot unless ChaseEnv's client-side in-flight guard (AckGuard, max_inflight 1, min_send 5 ms; the controller's own in-flight count when it has one) withholds it — `skip` = withheld slots); `base:` = the SAC run's base controller alone in that env (a = 0); SAC labels are `sac:<tag>@<train speed>x<train size>/seed<k>`.  Error budget columns as in `reports/classical.md`: `junction ±5` / `transient ±20` = share of flagged ticks near a path boundary; misses split into `timing` / `forecast` / `dither/clip`; `H` = forecast horizon, `d̂` / `d` = estimated / true send→apply delay (ms), `skip` = sends withheld by the guard.

## Headline

Profile **nominal**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_lead@200x50 | base:residual_lead@200x50 | sac:residual_lead@100x10 | base:residual_lead@100x10 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|---|---|
| 100 | 10 | **lead** 9.71 (3) | 12.33 ± 0.73 (1 ± 1) [3 seeds] | 9.90 ± 0.00 (3 ± 0) [3 seeds] | 6.71 (5) | 9.90 (3) | 19.24 (2) | 65.97 (0) | 0.00 (100) |
| 200 | 50 | **lead** 1.74 (28) | 1.50 ± 0.06 (33 ± 2) [3 seeds] | 1.72 ± 0.00 (24 ± 0) [3 seeds] | 2.23 (18) | 1.72 (24) | 1.30 (34) | 37.17 (5) | 0.00 (100) |
| 300 | 25 | **abg** 1.39 (31) | 1.38 ± 0.08 (29 ± 4) [3 seeds] | 1.43 ± 0.00 (27 ± 0) [3 seeds] | 1.73 (18) | 1.43 (27) | 2.26 (27) | 41.72 (0) | 0.00 (100) |

Profile **harsh**, entries are mean Error % (pass %); SAC groups: mean ± std across seeds.

| speed | size | best classical | sac:residual_lead@200x50 | base:residual_lead@200x50 | sac:residual_lead@100x10 | base:residual_lead@100x10 | sac:pure@200x50 | base:pure@200x50 | oracle |
|---|---|---|---|---|---|---|---|---|---|
| 100 | 10 | **lead** 4.96 (7) | 12.80 ± 0.27 (0 ± 0) [3 seeds] | 9.52 ± 0.00 (4 ± 0) [3 seeds] | 11.15 (1) | 9.52 (4) | 36.37 (0) | 63.37 (0) | 4.87 (74) |
| 200 | 50 | **lead** 2.31 (22) | 5.29 ± 0.39 (11 ± 2) [3 seeds] | 4.40 ± 0.00 (19 ± 0) [3 seeds] | 5.74 (9) | 4.40 (19) | 21.17 (0) | 38.32 (3) | 2.07 (84) |
| 300 | 25 | **lead** 2.14 (24) | 7.36 ± 1.44 (1 ± 1) [3 seeds] | 3.10 ± 0.00 (19 ± 0) [3 seeds] | 6.18 (1) | 3.10 (19) | 36.61 (0) | 39.69 (1) | 1.17 (86) |


## Paired differences

Baseline: **lead** (paired over path index; negative Δ mean / positive Δ pass = better).

| profile | speed | size | method | n | Δ mean % [95 % CI] | Δ pass % [95 % CI] | win % |
|---|---|---|---|---|---|---|---|
| nominal | 100 | 10 | abg | 96 | +9.40 [+7.74, +11.08] | -2 [-5, +0] | 4 |
| nominal | 100 | 10 | oracle | 96 | -9.71 [-10.99, -8.54] | +97 [+93, +100] | 97 |
| nominal | 100 | 10 | sac:residual_lead@200x50/seed0 | 96 | +3.65 [+2.65, +4.78] | -2 [-5, +0] | 26 |
| nominal | 100 | 10 | base:residual_lead@200x50/seed0 | 96 | +0.18 [-0.35, +0.74] | +0 [+0, +0] | 43 |
| nominal | 100 | 10 | sac:residual_lead@200x50/seed1 | 96 | +2.16 [+1.34, +3.04] | -3 [-7, +0] | 27 |
| nominal | 100 | 10 | base:residual_lead@200x50/seed1 | 96 | +0.18 [-0.35, +0.74] | +0 [+0, +0] | 43 |
| nominal | 100 | 10 | sac:residual_lead@200x50/seed2 | 96 | +2.04 [+1.25, +2.80] | +0 [-4, +4] | 29 |
| nominal | 100 | 10 | base:residual_lead@200x50/seed2 | 96 | +0.18 [-0.35, +0.74] | +0 [+0, +0] | 43 |
| nominal | 100 | 10 | sac:residual_lead@100x10/seed0 | 96 | -3.01 [-3.81, -2.25] | +2 [+0, +5] | 72 |
| nominal | 100 | 10 | base:residual_lead@100x10/seed0 | 96 | +0.18 [-0.35, +0.74] | +0 [+0, +0] | 43 |
| nominal | 100 | 10 | sac:pure@200x50/seed0 | 96 | +9.53 [+7.75, +11.29] | -1 [-4, +2] | 11 |
| nominal | 100 | 10 | base:pure@200x50/seed0 | 96 | +56.26 [+52.62, +59.64] | -3 [-7, +0] | 1 |
| nominal | 200 | 50 | abg | 96 | +0.18 [+0.01, +0.36] | -2 [-10, +6] | 33 |
| nominal | 200 | 50 | oracle | 96 | -1.74 [-1.96, -1.53] | +72 [+62, +80] | 93 |
| nominal | 200 | 50 | sac:residual_lead@200x50/seed0 | 96 | -0.20 [-0.43, +0.01] | +3 [-7, +13] | 54 |
| nominal | 200 | 50 | base:residual_lead@200x50/seed0 | 96 | -0.02 [-0.26, +0.20] | -4 [-11, +3] | 44 |
| nominal | 200 | 50 | sac:residual_lead@200x50/seed1 | 96 | -0.21 [-0.45, +0.02] | +7 [-2, +17] | 51 |
| nominal | 200 | 50 | base:residual_lead@200x50/seed1 | 96 | -0.02 [-0.26, +0.20] | -4 [-11, +3] | 44 |
| nominal | 200 | 50 | sac:residual_lead@200x50/seed2 | 96 | -0.33 [-0.52, -0.13] | +4 [-5, +12] | 58 |
| nominal | 200 | 50 | base:residual_lead@200x50/seed2 | 96 | -0.02 [-0.26, +0.20] | -4 [-11, +3] | 44 |
| nominal | 200 | 50 | sac:residual_lead@100x10/seed0 | 96 | +0.49 [+0.22, +0.77] | -10 [-21, -1] | 35 |
| nominal | 200 | 50 | base:residual_lead@100x10/seed0 | 96 | -0.02 [-0.26, +0.20] | -4 [-11, +3] | 44 |
| nominal | 200 | 50 | sac:pure@200x50/seed0 | 96 | -0.45 [-0.66, -0.24] | +6 [-3, +16] | 61 |
| nominal | 200 | 50 | base:pure@200x50/seed0 | 96 | +35.42 [+31.26, +39.18] | -23 [-33, -12] | 4 |
| nominal | 300 | 25 | abg | 96 | -0.03 [-0.18, +0.11] | +1 [-11, +14] | 48 |
| nominal | 300 | 25 | oracle | 96 | -1.42 [-1.58, -1.26] | +70 [+60, +79] | 96 |
| nominal | 300 | 25 | sac:residual_lead@200x50/seed0 | 96 | -0.09 [-0.23, +0.05] | +4 [-7, +16] | 60 |
| nominal | 300 | 25 | base:residual_lead@200x50/seed0 | 96 | +0.00 [-0.16, +0.15] | -3 [-14, +7] | 42 |
| nominal | 300 | 25 | sac:residual_lead@200x50/seed1 | 96 | -0.10 [-0.27, +0.08] | -3 [-15, +8] | 53 |
| nominal | 300 | 25 | base:residual_lead@200x50/seed1 | 96 | +0.00 [-0.16, +0.15] | -3 [-14, +7] | 42 |
| nominal | 300 | 25 | sac:residual_lead@200x50/seed2 | 96 | +0.07 [-0.09, +0.22] | -4 [-15, +6] | 44 |
| nominal | 300 | 25 | base:residual_lead@200x50/seed2 | 96 | +0.00 [-0.16, +0.15] | -3 [-14, +7] | 42 |
| nominal | 300 | 25 | sac:residual_lead@100x10/seed0 | 96 | +0.31 [+0.13, +0.49] | -12 [-23, -3] | 35 |
| nominal | 300 | 25 | base:residual_lead@100x10/seed0 | 96 | +0.00 [-0.16, +0.15] | -3 [-14, +7] | 42 |
| nominal | 300 | 25 | sac:pure@200x50/seed0 | 96 | +0.84 [+0.39, +1.37] | -3 [-16, +8] | 32 |
| nominal | 300 | 25 | base:pure@200x50/seed0 | 96 | +40.30 [+36.66, +43.99] | -30 [-40, -21] | 0 |
| harsh | 100 | 10 | abg | 96 | +6.40 [+5.01, +7.94] | -5 [-10, -1] | 20 |
| harsh | 100 | 10 | oracle | 96 | -0.09 [-2.20, +2.20] | +67 [+57, +75] | 76 |
| harsh | 100 | 10 | sac:residual_lead@200x50/seed0 | 96 | +8.03 [+5.79, +10.40] | -6 [-11, -2] | 15 |
| harsh | 100 | 10 | base:residual_lead@200x50/seed0 | 96 | +4.56 [+2.40, +6.88] | -3 [-7, +1] | 33 |
| harsh | 100 | 10 | sac:residual_lead@200x50/seed1 | 96 | +8.05 [+5.85, +10.31] | -7 [-12, -3] | 12 |
| harsh | 100 | 10 | base:residual_lead@200x50/seed1 | 96 | +4.56 [+2.40, +6.88] | -3 [-7, +1] | 33 |
| harsh | 100 | 10 | sac:residual_lead@200x50/seed2 | 96 | +7.46 [+5.41, +9.67] | -7 [-12, -3] | 16 |
| harsh | 100 | 10 | base:residual_lead@200x50/seed2 | 96 | +4.56 [+2.40, +6.88] | -3 [-7, +1] | 33 |
| harsh | 100 | 10 | sac:residual_lead@100x10/seed0 | 96 | +6.20 [+3.98, +8.50] | -6 [-11, -2] | 22 |
| harsh | 100 | 10 | base:residual_lead@100x10/seed0 | 96 | +4.56 [+2.40, +6.88] | -3 [-7, +1] | 33 |
| harsh | 100 | 10 | sac:pure@200x50/seed0 | 96 | +31.42 [+28.08, +34.74] | -7 [-12, -3] | 0 |
| harsh | 100 | 10 | base:pure@200x50/seed0 | 96 | +58.42 [+54.32, +62.28] | -7 [-12, -3] | 0 |
| harsh | 200 | 50 | abg | 96 | +0.82 [+0.33, +1.30] | +5 [-2, +13] | 38 |
| harsh | 200 | 50 | oracle | 96 | -0.24 [-1.60, +1.58] | +62 [+51, +73] | 81 |
| harsh | 200 | 50 | sac:residual_lead@200x50/seed0 | 96 | +2.61 [+1.29, +4.35] | -10 [-18, -4] | 26 |
| harsh | 200 | 50 | base:residual_lead@200x50/seed0 | 96 | +2.09 [+0.71, +3.83] | -3 [-11, +5] | 45 |
| harsh | 200 | 50 | sac:residual_lead@200x50/seed1 | 96 | +2.81 [+1.46, +4.54] | -8 [-16, -1] | 22 |
| harsh | 200 | 50 | base:residual_lead@200x50/seed1 | 96 | +2.09 [+0.71, +3.83] | -3 [-11, +5] | 45 |
| harsh | 200 | 50 | sac:residual_lead@200x50/seed2 | 96 | +3.52 [+2.19, +5.23] | -12 [-21, -4] | 18 |
| harsh | 200 | 50 | base:residual_lead@200x50/seed2 | 96 | +2.09 [+0.71, +3.83] | -3 [-11, +5] | 45 |
| harsh | 200 | 50 | sac:residual_lead@100x10/seed0 | 96 | +3.43 [+2.10, +5.15] | -12 [-21, -5] | 19 |
| harsh | 200 | 50 | base:residual_lead@100x10/seed0 | 96 | +2.09 [+0.71, +3.83] | -3 [-11, +5] | 45 |
| harsh | 200 | 50 | sac:pure@200x50/seed0 | 96 | +18.86 [+17.04, +20.81] | -22 [-30, -14] | 0 |
| harsh | 200 | 50 | base:pure@200x50/seed0 | 96 | +36.01 [+32.41, +39.54] | -19 [-27, -11] | 1 |
| harsh | 300 | 25 | abg | 96 | +0.18 [-0.16, +0.54] | -2 [-11, +7] | 45 |
| harsh | 300 | 25 | oracle | 96 | -0.97 [-1.74, -0.12] | +62 [+52, +73] | 89 |
| harsh | 300 | 25 | sac:residual_lead@200x50/seed0 | 96 | +6.86 [+5.77, +7.94] | -24 [-32, -16] | 2 |
| harsh | 300 | 25 | base:residual_lead@200x50/seed0 | 96 | +0.96 [+0.22, +1.82] | -5 [-15, +4] | 45 |
| harsh | 300 | 25 | sac:residual_lead@200x50/seed1 | 96 | +3.35 [+2.61, +4.17] | -22 [-30, -14] | 8 |
| harsh | 300 | 25 | base:residual_lead@200x50/seed1 | 96 | +0.96 [+0.22, +1.82] | -5 [-15, +4] | 45 |
| harsh | 300 | 25 | sac:residual_lead@200x50/seed2 | 96 | +5.45 [+4.47, +6.48] | -22 [-31, -14] | 5 |
| harsh | 300 | 25 | base:residual_lead@200x50/seed2 | 96 | +0.96 [+0.22, +1.82] | -5 [-15, +4] | 45 |
| harsh | 300 | 25 | sac:residual_lead@100x10/seed0 | 96 | +4.04 [+3.32, +4.88] | -23 [-31, -15] | 6 |
| harsh | 300 | 25 | base:residual_lead@100x10/seed0 | 96 | +0.96 [+0.22, +1.82] | -5 [-15, +4] | 45 |
| harsh | 300 | 25 | sac:pure@200x50/seed0 | 96 | +34.47 [+32.62, +36.44] | -24 [-32, -16] | 0 |
| harsh | 300 | 25 | base:pure@200x50/seed0 | 96 | +37.55 [+33.77, +41.26] | -23 [-32, -15] | 1 |


## Full tables


### nominal

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | nominal | 100 | 10 | lead | 9.71 | 20.47 | 3 | [0, 7] | 7 % | 45 % | 18 % | 82 % | 0 % | 66 | 0.6 | 0.1 | 3 |
| 5.5 ms | nominal | 100 | 10 | abg | 19.12 | 41.11 | 1 | [0, 3] | 4 % | 25 % | 17 % | 83 % | 0 % | 65 | 0.6 | 0.1 | 3 |
| 5.5 ms | nominal | 100 | 10 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 158 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_lead@200x50/seed0 | 13.36 | 30.12 | 1 | [0, 3] | 6 % | 34 % | 21 % | 54 % | 25 % | 66 | 0.6 | 0.1 | 213 |
| 5.5 ms | nominal | 100 | 10 | base:residual_lead@200x50/seed0 | 9.90 | 22.48 | 3 | [0, 7] | 7 % | 42 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 193 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_lead@200x50/seed1 | 11.87 | 25.42 | 0 | [0, 0] | 6 % | 35 % | 23 % | 56 % | 20 % | 66 | 0.6 | 0.1 | 176 |
| 5.5 ms | nominal | 100 | 10 | base:residual_lead@200x50/seed1 | 9.90 | 22.48 | 3 | [0, 7] | 7 % | 42 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 193 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_lead@200x50/seed2 | 11.75 | 28.36 | 3 | [0, 7] | 7 % | 37 % | 23 % | 57 % | 20 % | 66 | 0.6 | 0.1 | 243 |
| 5.5 ms | nominal | 100 | 10 | base:residual_lead@200x50/seed2 | 9.90 | 22.48 | 3 | [0, 7] | 7 % | 42 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 193 |
| 5.5 ms | nominal | 100 | 10 | sac:residual_lead@100x10/seed0 | 6.71 | 15.44 | 5 | [1, 10] | 10 % | 62 % | 21 % | 74 % | 4 % | 66 | 0.6 | 0.1 | 209 |
| 5.5 ms | nominal | 100 | 10 | base:residual_lead@100x10/seed0 | 9.90 | 22.48 | 3 | [0, 7] | 7 % | 42 % | 19 % | 81 % | 0 % | 66 | 0.6 | 0.1 | 193 |
| 5.5 ms | nominal | 100 | 10 | sac:pure@200x50/seed0 | 19.24 | 46.14 | 2 | [0, 5] | 6 % | 25 % | 18 % | 82 % | 0 % | nan | nan | 0.1 | 246 |
| 5.5 ms | nominal | 100 | 10 | base:pure@200x50/seed0 | 65.97 | 89.68 | 0 | [0, 0] | 4 % | 14 % | 7 % | 93 % | 0 % | nan | nan | 0.1 | 724 |
| 5.5 ms | nominal | 200 | 50 | lead | 1.74 | 3.18 | 28 | [20, 38] | 5 % | 85 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 0 |
| 5.5 ms | nominal | 200 | 50 | abg | 1.93 | 3.51 | 26 | [17, 35] | 4 % | 78 % | 10 % | 90 % | 0 % | 65 | 0.6 | 0.1 | 0 |
| 5.5 ms | nominal | 200 | 50 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 495 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_lead@200x50/seed0 | 1.55 | 2.93 | 31 | [22, 41] | 4 % | 83 % | 10 % | 82 % | 8 % | 66 | 0.6 | 0.1 | 810 |
| 5.5 ms | nominal | 200 | 50 | base:residual_lead@200x50/seed0 | 1.72 | 3.39 | 24 | [16, 33] | 4 % | 83 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 766 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_lead@200x50/seed1 | 1.53 | 3.43 | 35 | [27, 46] | 4 % | 79 % | 11 % | 84 % | 5 % | 66 | 0.6 | 0.1 | 698 |
| 5.5 ms | nominal | 200 | 50 | base:residual_lead@200x50/seed1 | 1.72 | 3.39 | 24 | [16, 33] | 4 % | 83 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 766 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_lead@200x50/seed2 | 1.42 | 3.22 | 32 | [23, 42] | 3 % | 81 % | 14 % | 79 % | 7 % | 66 | 0.6 | 0.1 | 764 |
| 5.5 ms | nominal | 200 | 50 | base:residual_lead@200x50/seed2 | 1.72 | 3.39 | 24 | [16, 33] | 4 % | 83 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 766 |
| 5.5 ms | nominal | 200 | 50 | sac:residual_lead@100x10/seed0 | 2.23 | 4.35 | 18 | [10, 25] | 6 % | 69 % | 15 % | 64 % | 21 % | 66 | 0.6 | 0.1 | 578 |
| 5.5 ms | nominal | 200 | 50 | base:residual_lead@100x10/seed0 | 1.72 | 3.39 | 24 | [16, 33] | 4 % | 83 % | 7 % | 93 % | 0 % | 66 | 0.6 | 0.1 | 766 |
| 5.5 ms | nominal | 200 | 50 | sac:pure@200x50/seed0 | 1.30 | 2.68 | 34 | [25, 45] | 10 % | 89 % | 16 % | 84 % | 0 % | nan | nan | 0.1 | 765 |
| 5.5 ms | nominal | 200 | 50 | base:pure@200x50/seed0 | 37.17 | 69.15 | 5 | [1, 10] | 2 % | 8 % | 16 % | 84 % | 0 % | nan | nan | 0.1 | 1448 |
| 5.5 ms | nominal | 300 | 25 | lead | 1.42 | 2.78 | 30 | [21, 40] | 5 % | 79 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 7 |
| 5.5 ms | nominal | 300 | 25 | abg | 1.39 | 2.92 | 31 | [22, 41] | 5 % | 79 % | 9 % | 91 % | 0 % | 65 | 0.6 | 0.1 | 6 |
| 5.5 ms | nominal | 300 | 25 | **oracle** | 0.00 | 0.00 | 100 | [100, 100] | 0 % | 0 % | 0 % | 0 % | 0 % | nan | nan | 0.1 | 1518 |
| 5.5 ms | nominal | 300 | 25 | sac:residual_lead@200x50/seed0 | 1.33 | 2.67 | 34 | [26, 44] | 6 % | 75 % | 16 % | 76 % | 8 % | 66 | 0.6 | 0.1 | 1649 |
| 5.5 ms | nominal | 300 | 25 | base:residual_lead@200x50/seed0 | 1.43 | 2.56 | 27 | [19, 36] | 5 % | 79 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 2418 |
| 5.5 ms | nominal | 300 | 25 | sac:residual_lead@200x50/seed1 | 1.32 | 2.62 | 27 | [19, 36] | 6 % | 79 % | 13 % | 77 % | 10 % | 66 | 0.6 | 0.1 | 1923 |
| 5.5 ms | nominal | 300 | 25 | base:residual_lead@200x50/seed1 | 1.43 | 2.56 | 27 | [19, 36] | 5 % | 79 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 2418 |
| 5.5 ms | nominal | 300 | 25 | sac:residual_lead@200x50/seed2 | 1.49 | 2.92 | 26 | [18, 35] | 7 % | 76 % | 13 % | 76 % | 11 % | 66 | 0.6 | 0.1 | 1808 |
| 5.5 ms | nominal | 300 | 25 | base:residual_lead@200x50/seed2 | 1.43 | 2.56 | 27 | [19, 36] | 5 % | 79 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 2418 |
| 5.5 ms | nominal | 300 | 25 | sac:residual_lead@100x10/seed0 | 1.73 | 3.26 | 18 | [10, 26] | 8 % | 72 % | 15 % | 68 % | 16 % | 66 | 0.6 | 0.1 | 1778 |
| 5.5 ms | nominal | 300 | 25 | base:residual_lead@100x10/seed0 | 1.43 | 2.56 | 27 | [19, 36] | 5 % | 79 % | 8 % | 92 % | 0 % | 66 | 0.6 | 0.1 | 2418 |
| 5.5 ms | nominal | 300 | 25 | sac:pure@200x50/seed0 | 2.26 | 7.38 | 27 | [19, 36] | 6 % | 50 % | 20 % | 80 % | 0 % | nan | nan | 0.1 | 2606 |
| 5.5 ms | nominal | 300 | 25 | base:pure@200x50/seed0 | 41.72 | 76.20 | 0 | [0, 0] | 1 % | 5 % | 14 % | 86 % | 0 % | nan | nan | 0.1 | 2438 |


### harsh

| clock | profile | speed | size | ctrl | mean % | p95 % | pass % | 95 % CI | junction ±5 | transient ±20 | timing | forecast | dither/clip | H ms | d̂ ms | d ms | skip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 ms | harsh | 100 | 10 | lead | 4.96 | 10.82 | 7 | [2, 12] | 19 % | 62 % | 21 % | 79 % | 0 % | 63 | 3.9 | 3.5 | 1648 |
| 5.5 ms | harsh | 100 | 10 | abg | 11.36 | 30.45 | 2 | [0, 5] | 8 % | 27 % | 24 % | 76 % | 0 % | 63 | 3.9 | 3.6 | 1648 |
| 5.5 ms | harsh | 100 | 10 | **oracle** | 4.87 | 31.21 | 74 | [65, 82] | 4 % | 10 % | 3 % | 97 % | 0 % | nan | nan | 2.4 | 3091 |
| 5.5 ms | harsh | 100 | 10 | sac:residual_lead@200x50/seed0 | 12.99 | 42.62 | 1 | [0, 3] | 9 % | 28 % | 23 % | 29 % | 47 % | 64 | 2.7 | 2.4 | 3207 |
| 5.5 ms | harsh | 100 | 10 | base:residual_lead@200x50/seed0 | 9.52 | 33.14 | 4 | [1, 8] | 10 % | 36 % | 12 % | 41 % | 46 % | 64 | 2.7 | 2.4 | 3272 |
| 5.5 ms | harsh | 100 | 10 | sac:residual_lead@200x50/seed1 | 13.01 | 38.34 | 0 | [0, 0] | 8 % | 27 % | 24 % | 28 % | 48 % | 64 | 2.8 | 2.4 | 3215 |
| 5.5 ms | harsh | 100 | 10 | base:residual_lead@200x50/seed1 | 9.52 | 33.14 | 4 | [1, 8] | 10 % | 36 % | 12 % | 41 % | 46 % | 64 | 2.7 | 2.4 | 3272 |
| 5.5 ms | harsh | 100 | 10 | sac:residual_lead@200x50/seed2 | 12.42 | 39.85 | 0 | [0, 0] | 9 % | 28 % | 24 % | 29 % | 47 % | 64 | 2.7 | 2.4 | 3267 |
| 5.5 ms | harsh | 100 | 10 | base:residual_lead@200x50/seed2 | 9.52 | 33.14 | 4 | [1, 8] | 10 % | 36 % | 12 % | 41 % | 46 % | 64 | 2.7 | 2.4 | 3272 |
| 5.5 ms | harsh | 100 | 10 | sac:residual_lead@100x10/seed0 | 11.15 | 40.52 | 1 | [0, 3] | 9 % | 29 % | 19 % | 31 % | 50 % | 64 | 2.8 | 2.4 | 3203 |
| 5.5 ms | harsh | 100 | 10 | base:residual_lead@100x10/seed0 | 9.52 | 33.14 | 4 | [1, 8] | 10 % | 36 % | 12 % | 41 % | 46 % | 64 | 2.7 | 2.4 | 3272 |
| 5.5 ms | harsh | 100 | 10 | sac:pure@200x50/seed0 | 36.37 | 66.02 | 0 | [0, 0] | 5 % | 19 % | 11 % | 89 % | 0 % | nan | nan | 2.4 | 3196 |
| 5.5 ms | harsh | 100 | 10 | base:pure@200x50/seed0 | 63.37 | 93.71 | 0 | [0, 0] | 3 % | 14 % | 9 % | 91 % | 0 % | nan | nan | 2.7 | 2900 |
| 5.5 ms | harsh | 200 | 50 | lead | 2.31 | 5.28 | 22 | [14, 30] | 5 % | 65 % | 16 % | 84 % | 0 % | 71 | 5.8 | 5.5 | 12738 |
| 5.5 ms | harsh | 200 | 50 | abg | 3.13 | 8.75 | 27 | [19, 35] | 3 % | 46 % | 19 % | 81 % | 0 % | 71 | 5.8 | 5.5 | 12722 |
| 5.5 ms | harsh | 200 | 50 | **oracle** | 2.07 | 11.39 | 84 | [77, 92] | 5 % | 14 % | 2 % | 98 % | 0 % | nan | nan | 4.8 | 13793 |
| 5.5 ms | harsh | 200 | 50 | sac:residual_lead@200x50/seed0 | 4.92 | 12.94 | 11 | [5, 19] | 4 % | 33 % | 14 % | 35 % | 51 % | 71 | 5.1 | 4.8 | 13965 |
| 5.5 ms | harsh | 200 | 50 | base:residual_lead@200x50/seed0 | 4.40 | 12.10 | 19 | [11, 27] | 5 % | 39 % | 9 % | 47 % | 44 % | 71 | 5.1 | 4.8 | 13951 |
| 5.5 ms | harsh | 200 | 50 | sac:residual_lead@200x50/seed1 | 5.12 | 13.07 | 14 | [7, 21] | 5 % | 33 % | 14 % | 35 % | 51 % | 71 | 5.2 | 4.9 | 13823 |
| 5.5 ms | harsh | 200 | 50 | base:residual_lead@200x50/seed1 | 4.40 | 12.10 | 19 | [11, 27] | 5 % | 39 % | 9 % | 47 % | 44 % | 71 | 5.1 | 4.8 | 13951 |
| 5.5 ms | harsh | 200 | 50 | sac:residual_lead@200x50/seed2 | 5.83 | 13.36 | 9 | [4, 16] | 5 % | 29 % | 17 % | 30 % | 53 % | 71 | 5.2 | 4.8 | 13942 |
| 5.5 ms | harsh | 200 | 50 | base:residual_lead@200x50/seed2 | 4.40 | 12.10 | 19 | [11, 27] | 5 % | 39 % | 9 % | 47 % | 44 % | 71 | 5.1 | 4.8 | 13951 |
| 5.5 ms | harsh | 200 | 50 | sac:residual_lead@100x10/seed0 | 5.74 | 13.19 | 9 | [4, 16] | 5 % | 33 % | 15 % | 32 % | 53 % | 71 | 5.1 | 4.8 | 13761 |
| 5.5 ms | harsh | 200 | 50 | base:residual_lead@100x10/seed0 | 4.40 | 12.10 | 19 | [11, 27] | 5 % | 39 % | 9 % | 47 % | 44 % | 71 | 5.1 | 4.8 | 13951 |
| 5.5 ms | harsh | 200 | 50 | sac:pure@200x50/seed0 | 21.17 | 36.73 | 0 | [0, 0] | 3 % | 11 % | 13 % | 87 % | 0 % | nan | nan | 4.8 | 13813 |
| 5.5 ms | harsh | 200 | 50 | base:pure@200x50/seed0 | 38.32 | 68.13 | 3 | [0, 7] | 2 % | 7 % | 13 % | 87 % | 0 % | nan | nan | 4.0 | 14284 |
| 5.5 ms | harsh | 300 | 25 | lead | 2.14 | 4.60 | 24 | [16, 32] | 9 % | 54 % | 19 % | 81 % | 0 % | 75 | 8.7 | 8.7 | 31669 |
| 5.5 ms | harsh | 300 | 25 | abg | 2.32 | 5.41 | 22 | [14, 30] | 7 % | 45 % | 17 % | 83 % | 0 % | 75 | 8.7 | 8.7 | 31840 |
| 5.5 ms | harsh | 300 | 25 | **oracle** | 1.17 | 9.48 | 86 | [79, 93] | 8 % | 22 % | 2 % | 98 % | 0 % | nan | nan | 8.4 | 31997 |
| 5.5 ms | harsh | 300 | 25 | sac:residual_lead@200x50/seed0 | 9.00 | 20.85 | 0 | [0, 0] | 4 % | 15 % | 29 % | 22 % | 48 % | 58 | 8.3 | 8.3 | 32086 |
| 5.5 ms | harsh | 300 | 25 | base:residual_lead@200x50/seed0 | 3.10 | 11.01 | 19 | [11, 27] | 8 % | 41 % | 11 % | 55 % | 34 % | 75 | 8.3 | 8.3 | 32026 |
| 5.5 ms | harsh | 300 | 25 | sac:residual_lead@200x50/seed1 | 5.49 | 12.46 | 2 | [0, 5] | 5 % | 24 % | 24 % | 25 % | 51 % | 75 | 8.3 | 8.3 | 32023 |
| 5.5 ms | harsh | 300 | 25 | base:residual_lead@200x50/seed1 | 3.10 | 11.01 | 19 | [11, 27] | 8 % | 41 % | 11 % | 55 % | 34 % | 75 | 8.3 | 8.3 | 32026 |
| 5.5 ms | harsh | 300 | 25 | sac:residual_lead@200x50/seed2 | 7.59 | 18.12 | 2 | [0, 5] | 3 % | 16 % | 30 % | 24 % | 46 % | 58 | 8.3 | 8.3 | 32038 |
| 5.5 ms | harsh | 300 | 25 | base:residual_lead@200x50/seed2 | 3.10 | 11.01 | 19 | [11, 27] | 8 % | 41 % | 11 % | 55 % | 34 % | 75 | 8.3 | 8.3 | 32026 |
| 5.5 ms | harsh | 300 | 25 | sac:residual_lead@100x10/seed0 | 6.18 | 12.63 | 1 | [0, 3] | 4 % | 22 % | 25 % | 23 % | 52 % | 75 | 8.3 | 8.3 | 31980 |
| 5.5 ms | harsh | 300 | 25 | base:residual_lead@100x10/seed0 | 3.10 | 11.01 | 19 | [11, 27] | 8 % | 41 % | 11 % | 55 % | 34 % | 75 | 8.3 | 8.3 | 32026 |
| 5.5 ms | harsh | 300 | 25 | sac:pure@200x50/seed0 | 36.61 | 52.48 | 0 | [0, 0] | 1 % | 6 % | 9 % | 91 % | 0 % | nan | nan | 8.3 | 31958 |
| 5.5 ms | harsh | 300 | 25 | base:pure@200x50/seed0 | 39.69 | 70.07 | 1 | [0, 3] | 1 % | 5 % | 13 % | 87 % | 0 % | nan | nan | 9.0 | 31928 |
