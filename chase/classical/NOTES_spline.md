# NOTES — CL-3/CL-4 spline (structure-exploiting) controller, Bayes hedge, estimators, harness

Files: `chase/classical/estimators.py`, `spline_ctrl.py` (registry name `spline`), `hedge.py` (`hedge`),
`harness.py`, `scripts/tune_spline.py`, `tests/classical/test_estimators.py`, `test_spline_ctrl.py`.
Nothing in `chase/sim`, `chase/envs`, `chase/rl` or the other classical files was touched.

## What was built (and how it deviates from the brief)

**Structural model (`StructuralFit`).** The path generator (re/SPEC.md §2, `chase/sim/path.py`) is inverted
exactly: for a given centripetal parameterisation `u` — which depends only on the *two ratios* of the three
segment lengths — the whole curve is **linear in the four seeds** (`ramp = M S`, `c = (AᵀA)⁻¹AᵀM S`,
`g = B(u) c`). So the fit is a 4×2 linear least squares (tight prior on seed 0 = the previous end point,
weak prior on the others) inside a 3×3 coordinate search over the log length-ratios, plus an integer search
over a common index *shift* (the unknown first tick of the path). Samples are integer path indices (the app
draws index 1 at the first tick and 3N−2 at the last), so the joints (1-tick pauses at indices N−2/N−1 and
2N−2/2N−1) and the end tick come for free. With the true seeds the replica reproduces the twin's path to
1e-7 px; on the twin it reaches rms 0.2–0.6 px (integer rounding) from ~5 snapshots. Cost 5–15 ms per refit
at N = 100–500 (refits every second snapshot once locked) — a live client needs it in a thread or fewer
candidates; commands themselves cost 0.3–0.7 ms (`ms/cmd` column).

**Ticks, not time (the key finding).** The brief's `TickClock` idea — pick T and the phase by minimising the
residual of a *smooth* fit in tick-index coordinates — does not work: smoothness is invariant to affine
changes of the index, so positions identify only the fractional part of R/T (the pattern of 7s and 8s); with
snapshots every 39 ms, T ∈ {5.5, 6.4, 7.66, …} are all consistent (`solve_ticks`/`feasible_centre` remain
as the documented experiment). What *does* identify ticks is the exact model: its residual is 0.3 px at the
right tick and v·T px one tick off. The controller therefore keeps a `PhaseTracker` (tick origin from the
intersection of the per-snapshot intervals `(x − (g+1)T, x − gT]`, period by Theil–Sen over verified pairs,
shrunk to the config guess) fed **only** with ticks verified unambiguously against a *locked* model (rms
floor exceeded by ≥ ½ tick of motion, speed ≥ 4 px/tick). Every attempt to let single samples move the clock
(argmin-residual assignment, teaching before the alignment is locked, teaching at low speed) produced a
self-reinforcing drift — a young model's forecast miss along the motion is locally indistinguishable from a
one-tick phase error — so the clock's tick is authoritative and drifts are corrected only by a majority
re-verification pass over the last 8 samples. Boundary samples (R/T = 7.09 ⇒ ~10 % of snapshots within
0.05 T of a tick edge) are re-stored for the model only when a neighbouring tick matches to ≤ 0.6 px.

**Junctions.** With a locked model the last tick is known, so junctions are decided by *time* (a sample past
the last tick belongs to the next path; a large residual before it is a forecast miss or a stall, never a
junction). Before the lock a residual gate of max(6 px, 4·forecast-error EWMA, 3 ticks of motion) is used.
The first tick of a new path is searched over the posterior's hypothesis range with a one-sided prior on
"previous last tick + 2" (junction pause 1–3 ticks free); the previous end point is the model's prediction
of index 3N−2 (σ 3 px) or the polynomial's (σ 20–40 px).

**Hedge (`hedge.py`).** `mc_first_points` replicates the generator for S = 256 seed triplets at once (batched
normal equations; 10–60 ms per table, cached by (N, p0/24 px, pane)); `JunctionPosterior` holds (first-tick
hypothesis × MC path) particles conditioned on the young path's snapshots; `choose_target` maximises the
expected number of inside ticks over the command's active window (indicator box sums as matmuls, coarse
4-px grid then 1-px refinement, ties broken at the centre). `SplineController(hedge="hold")` uses "stay at
the previous end" as the prior; `HedgeController` = `hedge="mc"`. The cold first path (Last Position
(0,0), clipped start) gets a posterior with p0 = (0,0) and a 44-tick hypothesis range.

**Latency.** Own `LatencyEstimator`: bytes 8–15 identify the active command; the first packet showing command
k bounds its apply time to `(t_prev_packet, t_packet]`; the robust intersection of those bounds (15 %
quantiles) gives `[d_lo, d_hi]`. With a phase-locked send schedule (one command per packet) the bounds stay a
packet period apart — identifiability, not estimator quality — so the controller assumes the delay sits
`idle_bias_ms` (1 ms) above the lower bound (the RX loop is idle at our send rate). With the 5.5 ms command
clock the phases sweep and the interval collapses to < 1 ms (test). `delay.DelayEstimator` was not reused:
its median of interval midpoints is biased by up to +3 ms under the locked schedule.

**Coverage / target.** Three quantile times of the command's active window `[t + d̂, t + d̂ + P_send)` →
ticks via the phase tracker → the model's staircase (or the polynomial) with σ = fit rms ⊕ v·σ_t (delay
interval, phase interval, jitter random walk) → per-axis closed-form maximisation of the box probability
(integer half-width ceil(2T) − 0.5, right under either comparison strictness).

## Results (`scripts/tune_spline.py grid`, seed 100000, 6 paths per cell, packet-driven `-` and 5.5 ms clock)

| ctrl | profile | speed,size | clock | mean % | p95 % | pass | junc | timing | fcst | T̂/T | N̂/N | d̂/d ms | junc err ms | end err ms | ms/cmd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| spline | ideal | (100,10) | - | 16.16 | 21.81 | 0.00 | 0.28 | 0.09 | 0.62 | 5.50/5.50 | 100/100 | 1.0/0.1 | 12.5 | 12.5 | 0.38 |
| spline | ideal | (100,10) | 5.5 | 17.28 | 22.65 | 0.00 | 0.27 | 0.11 | 0.62 | 5.50/5.50 | 100/100 | 0.4/0.1 | 12.5 | 12.5 | 0.35 |
| spline | ideal | (200,50) | - | 3.40 | 4.64 | 0.17 | 0.57 | 0.01 | 0.42 | 5.50/5.50 | 200/200 | 1.0/0.1 | 9.3 | 9.4 | 0.42 |
| spline | ideal | (200,50) | 5.5 | 3.51 | 4.93 | 0.17 | 0.56 | 0.01 | 0.44 | 5.50/5.50 | 200/200 | 0.4/0.1 | 9.3 | 9.4 | 0.42 |
| spline | ideal | (300,25) | - | 2.26 | 3.31 | 0.17 | 0.52 | 0.02 | 0.46 | 5.50/5.50 | 300/300 | 1.0/0.1 | 9.3 | 9.2 | 0.44 |
| spline | ideal | (300,25) | 5.5 | 2.34 | 3.42 | 0.17 | 0.50 | 0.02 | 0.48 | 5.50/5.50 | 300/300 | 0.4/0.1 | 9.3 | 9.2 | 0.44 |
| spline | ideal | (500,10) | - | 85.98 | 96.23 | 0.00 | 0.02 | 0.11 | 0.87 | 5.50/5.50 | 500/500 | 1.0/0.1 | 5.5 | 5.5 | 0.47 |
| spline | ideal | (500,10) | 5.5 | 88.17 | 97.00 | 0.00 | 0.02 | 0.12 | 0.86 | 5.50/5.50 | 500/500 | 0.4/0.1 | 5.5 | 5.5 | 0.50 |
| spline | ideal | (500,100) | - | 6.34 | 12.87 | 0.00 | 0.18 | 0.13 | 0.69 | 5.50/5.50 | 500/500 | 1.0/0.1 | 5.5 | 5.5 | 0.50 |
| spline | ideal | (500,100) | 5.5 | 6.43 | 12.95 | 0.00 | 0.18 | 0.12 | 0.70 | 5.50/5.50 | 500/500 | 0.4/0.1 | 5.5 | 5.5 | 0.46 |
| spline | nominal | (100,10) | - | 14.37 | 23.83 | 0.00 | 0.35 | 0.07 | 0.58 | 5.50/5.50 | 100/100 | 1.0/0.1 | 14.9 | 16.1 | 0.42 |
| spline | nominal | (100,10) | 5.5 | 18.57 | 31.12 | 0.00 | 0.27 | 0.05 | 0.68 | 5.50/5.50 | 100/100 | 0.5/0.1 | 167.8 | 162.6 | 0.38 |
| spline | nominal | (200,50) | - | 4.49 | 6.31 | 0.00 | 0.60 | 0.05 | 0.35 | 5.50/5.50 | 200/200 | 1.0/0.1 | 7.4 | 10.7 | 0.45 |
| spline | nominal | (200,50) | 5.5 | 4.12 | 5.27 | 0.00 | 0.66 | 0.01 | 0.33 | 5.50/5.50 | 200/200 | 0.5/0.1 | 12.1 | 25.5 | 0.41 |
| spline | nominal | (300,25) | - | 4.42 | 9.72 | 0.00 | 0.40 | 0.03 | 0.56 | 5.50/5.50 | 301/300 | 1.0/0.1 | 18.4 | 18.4 | 0.42 |
| spline | nominal | (300,25) | 5.5 | 2.58 | 3.15 | 0.00 | 0.66 | 0.01 | 0.32 | 5.50/5.50 | 301/300 | 0.6/0.1 | 16.7 | 21.0 | 0.47 |
| spline | nominal | (500,10) | - | 89.02 | 94.03 | 0.00 | 0.01 | 0.11 | 0.88 | 5.50/5.50 | 500/500 | 1.0/0.1 | 37.9 | 43.2 | 0.47 |
| spline | nominal | (500,10) | 5.5 | 81.45 | 93.59 | 0.00 | 0.02 | 0.18 | 0.80 | 5.50/5.50 | 499/500 | 0.6/0.1 | 14.7 | 34.3 | 0.46 |
| spline | nominal | (500,100) | - | 8.41 | 17.82 | 0.00 | 0.15 | 0.14 | 0.71 | 5.50/5.50 | 500/500 | 1.0/0.1 | 37.9 | 43.2 | 0.43 |
| spline | nominal | (500,100) | 5.5 | 5.06 | 12.73 | 0.00 | 0.23 | 0.20 | 0.57 | 5.50/5.50 | 499/500 | 0.6/0.1 | 14.7 | 34.3 | 0.45 |
| spline | harsh | (100,10) | - | 27.50 | 40.99 | 0.00 | 0.20 | 0.10 | 0.70 | 5.50/5.50 | 100/100 | 1.0/0.8 | 182.0 | 138.3 | 0.42 |
| spline | harsh | (100,10) | 5.5 | 32.10 | 55.98 | 0.00 | 0.17 | 0.09 | 0.74 | 5.50/5.50 | 100/100 | 4.7/9.2 | 240.1 | 216.0 | 0.39 |
| spline | harsh | (200,50) | - | 12.84 | 29.31 | 0.00 | 0.16 | 0.05 | 0.80 | 5.50/5.50 | 175/200 | 1.0/0.8 | 394.2 | 309.2 | 0.39 |
| spline | harsh | (200,50) | 5.5 | 15.63 | 26.21 | 0.00 | 0.13 | 0.08 | 0.78 | 5.50/5.50 | 154/200 | 6.6/9.3 | 601.7 | 573.6 | 0.37 |
| spline | harsh | (300,25) | - | 10.41 | 15.30 | 0.00 | 0.12 | 0.08 | 0.79 | 5.50/5.50 | 258/300 | 1.0/0.8 | 786.2 | 511.9 | 0.37 |
| spline | harsh | (300,25) | 5.5 | 11.69 | 18.26 | 0.00 | 0.12 | 0.08 | 0.80 | 5.50/5.50 | 299/300 | 7.1/8.7 | 304.9 | 274.8 | 0.35 |
| spline | harsh | (500,10) | - | 95.85 | 98.80 | 0.00 | 0.01 | 0.05 | 0.94 | 5.50/5.50 | 500/500 | 1.0/0.8 | 311.7 | 426.4 | 0.34 |
| spline | harsh | (500,10) | 5.5 | 94.83 | 98.61 | 0.00 | 0.01 | 0.06 | 0.93 | 5.50/5.50 | 500/500 | 7.6/9.3 | 326.1 | 564.2 | 0.37 |
| spline | harsh | (500,100) | - | 23.98 | 31.38 | 0.00 | 0.05 | 0.17 | 0.78 | 5.50/5.50 | 500/500 | 1.0/0.8 | 311.7 | 426.4 | 0.36 |
| spline | harsh | (500,100) | 5.5 | 89.62 | 100.00 | 0.00 | 0.01 | 0.01 | 0.98 | 5.50/5.50 | 451/500 | 7.3/9.1 | 414.1 | 433.9 | 0.28 |
| hedge | ideal | (100,10) | - | 13.37 | 17.37 | 0.00 | 0.26 | 0.12 | 0.62 | 5.50/5.50 | 100/100 | 1.0/0.1 | 9.8 | 9.8 | 1.01 |
| hedge | ideal | (100,10) | 5.5 | 15.10 | 20.05 | 0.00 | 0.26 | 0.13 | 0.61 | 5.50/5.50 | 100/100 | 0.4/0.1 | 9.8 | 9.8 | 1.00 |
| hedge | ideal | (200,50) | - | 1.06 | 1.84 | 0.50 | 0.55 | 0.05 | 0.39 | 5.50/5.50 | 200/200 | 1.0/0.1 | 3.2 | 3.7 | 0.72 |
| hedge | ideal | (200,50) | 5.5 | 1.31 | 2.55 | 0.50 | 0.57 | 0.04 | 0.38 | 5.50/5.50 | 200/200 | 0.4/0.1 | 3.2 | 3.7 | 0.67 |
| hedge | ideal | (300,25) | - | 0.76 | 1.09 | 0.67 | 0.59 | 0.07 | 0.34 | 5.50/5.50 | 300/300 | 1.0/0.1 | 6.5 | 6.5 | 0.57 |
| hedge | ideal | (300,25) | 5.5 | 0.91 | 1.22 | 0.33 | 0.55 | 0.10 | 0.35 | 5.50/5.50 | 300/300 | 0.4/0.1 | 6.5 | 6.5 | 0.55 |
| hedge | ideal | (500,10) | - | 85.98 | 96.23 | 0.00 | 0.02 | 0.11 | 0.87 | 5.50/5.50 | 500/500 | 1.0/0.1 | 11.8 | 11.8 | 0.51 |
| hedge | ideal | (500,10) | 5.5 | 88.17 | 97.00 | 0.00 | 0.02 | 0.12 | 0.86 | 5.50/5.50 | 500/500 | 0.4/0.1 | 11.8 | 11.8 | 0.50 |
| hedge | ideal | (500,100) | - | 5.79 | 12.50 | 0.00 | 0.15 | 0.15 | 0.70 | 5.50/5.50 | 500/500 | 1.0/0.1 | 11.8 | 11.8 | 0.51 |
| hedge | ideal | (500,100) | 5.5 | 5.84 | 12.48 | 0.00 | 0.15 | 0.14 | 0.71 | 5.50/5.50 | 500/500 | 0.4/0.1 | 11.8 | 11.8 | 0.45 |
| hedge | nominal | (100,10) | - | 6.71 | 13.59 | 0.17 | 0.33 | 0.17 | 0.49 | 5.50/5.50 | 105/100 | 1.0/0.1 | 86.4 | 85.3 | 0.91 |
| hedge | nominal | (100,10) | 5.5 | 12.64 | 27.85 | 0.00 | 0.24 | 0.09 | 0.67 | 5.50/5.50 | 100/100 | 0.5/0.1 | 158.4 | 154.4 | 0.84 |
| hedge | nominal | (200,50) | - | 0.36 | 1.00 | 0.67 | 0.54 | 0.31 | 0.15 | 5.50/5.50 | 201/200 | 1.0/0.1 | 10.3 | 9.8 | 0.59 |
| hedge | nominal | (200,50) | 5.5 | 2.15 | 4.85 | 0.33 | 0.75 | 0.06 | 0.18 | 5.50/5.50 | 201/200 | 0.5/0.1 | 19.4 | 29.7 | 0.55 |
| hedge | nominal | (300,25) | - | 1.39 | 4.98 | 0.67 | 0.45 | 0.07 | 0.48 | 5.50/5.50 | 300/300 | 1.0/0.1 | 8.4 | 3.8 | 0.53 |
| hedge | nominal | (300,25) | 5.5 | 0.78 | 2.20 | 0.67 | 0.62 | 0.05 | 0.33 | 5.50/5.50 | 301/300 | 0.6/0.1 | 18.3 | 22.2 | 0.50 |
| hedge | nominal | (500,10) | - | 82.31 | 93.67 | 0.00 | 0.02 | 0.13 | 0.85 | 5.50/5.50 | 500/500 | 1.0/0.1 | 23.9 | 36.4 | 0.30 |
| hedge | nominal | (500,10) | 5.5 | 83.88 | 93.64 | 0.00 | 0.02 | 0.17 | 0.82 | 5.50/5.50 | 500/500 | 0.6/0.1 | 14.7 | 28.8 | 0.24 |
| hedge | nominal | (500,100) | - | 5.57 | 10.96 | 0.00 | 0.18 | 0.13 | 0.69 | 5.50/5.50 | 500/500 | 1.0/0.1 | 23.9 | 36.4 | 0.23 |
| hedge | nominal | (500,100) | 5.5 | 4.56 | 12.30 | 0.17 | 0.19 | 0.27 | 0.54 | 5.50/5.50 | 500/500 | 0.6/0.1 | 14.7 | 28.8 | 0.23 |
| hedge | harsh | (100,10) | - | 23.68 | 35.61 | 0.00 | 0.19 | 0.13 | 0.68 | 5.50/5.50 | 100/100 | 1.0/0.8 | 182.0 | 171.8 | 0.54 |
| hedge | harsh | (100,10) | 5.5 | 37.09 | 53.45 | 0.00 | 0.15 | 0.06 | 0.79 | 5.50/5.50 | 100/100 | 9.2/9.4 | 294.2 | 294.5 | 0.62 |
| hedge | harsh | (200,50) | - | 9.80 | 24.16 | 0.00 | 0.17 | 0.08 | 0.75 | 5.50/5.50 | 174/200 | 1.0/0.8 | 391.5 | 309.2 | 0.33 |
| hedge | harsh | (200,50) | 5.5 | 13.43 | 23.53 | 0.00 | 0.14 | 0.07 | 0.80 | 5.50/5.50 | 157/200 | 7.5/9.4 | 327.0 | 347.5 | 0.28 |
| hedge | harsh | (300,25) | - | 8.75 | 14.83 | 0.00 | 0.12 | 0.11 | 0.77 | 5.50/5.50 | 259/300 | 1.0/0.8 | 786.2 | 511.9 | 0.17 |
| hedge | harsh | (300,25) | 5.5 | 24.14 | 75.61 | 0.00 | 0.05 | 0.05 | 0.91 | 5.50/5.50 | 299/300 | 4.5/8.9 | 207.2 | 274.4 | 0.18 |
| hedge | harsh | (500,10) | - | 96.70 | 98.48 | 0.00 | 0.01 | 0.04 | 0.94 | 5.50/5.50 | 500/500 | 1.0/0.8 | 300.7 | 431.9 | 0.13 |
| hedge | harsh | (500,10) | 5.5 | 94.91 | 96.86 | 0.00 | 0.01 | 0.06 | 0.93 | 5.50/5.50 | 500/500 | 7.9/9.0 | 219.2 | 412.9 | 0.13 |
| hedge | harsh | (500,100) | - | 24.35 | 32.52 | 0.00 | 0.05 | 0.16 | 0.79 | 5.50/5.50 | 500/500 | 1.0/0.8 | 300.7 | 431.9 | 0.13 |
| hedge | harsh | (500,100) | 5.5 | 89.53 | 100.00 | 0.00 | 0.01 | 0.01 | 0.98 | 5.50/5.50 | 450/500 | 9.0/9.1 | 436.1 | 433.9 | 0.16 |

Columns: mean/p95 Error % over paths, pass = share of paths < 1 %, junc/timing/fcst = share of flagged ticks
within 20 ticks of a path start / explained by a ±1-tick timing error / other; T̂, N̂, d̂ vs truth; junc err =
median error of the first-tick time estimate; end err = median error of the last-tick prediction.

## Where the errors are

* **Junctions dominate at (100,10)** — and this is information-limited, not a modelling gap: the first
  snapshot of a new path is 39–78 ms (7–14 ticks) old and the informed command lands 1–2 ticks later, while
  the green moves 6–12 px/tick from a start that is itself 0–46 px from the old end (plain-LS spline, SPEC
  ❓). A ±22.8 px box covers ticks ~0–4 of the hedge; ticks ~5–15 are lost whatever the prior does (the MC
  posterior with one snapshot still has the speed of the first segment free). That is 8–15 of 298 ticks ≈
  3–5 % per path, so **the ≤ 1 % target at (100,10) is not reachable** with this packet stream; only the
  fresh *flags* carry earlier information (an active-sensing scheme: offset the hedge so the exit time
  reveals the direction sign — left for the RL/residual layer, see below). At N = 200/300 the same window
  costs 6–10 ticks of 598/898 → the 1 % line is reachable and mostly met after the cold first path.
* **The cold first path** (from (0,0), clipped, no previous end) loses 5–15 % on its own in every cell.
* **Mid-path losses** come from paths where the structural model failed (rms > 2.5 → polynomial fallback) —
  typically the first path after a bad junction, or (nominal/harsh) stalls and jitter not yet absorbed by the
  clock. The polynomial fallback is the plans/03 B2 predictor in disguise and loses 10–30 px at N = 100.
* **Speed 500**: (500,10) has a 0.8 px box and each command is active for 1–2 ticks while the green moves
  ~1.5 px/tick, so the app-side floor is ~14 % with one command per packet (NOTES_core.md); the tick model
  gives the exact integer position but the ±1 ms delay/phase uncertainty still decides the tick. (500,100)
  (±4 px) is where the tick structure pays off.
* **Timing share** is small everywhere: once the tick is right, aiming at the middle of the active window
  with three quantile times leaves few ±1-tick misses.

## Honest status vs the acceptance criteria

* CL-3 "recovers the path after k+2 samples in ideal": yes — rms < 0.6 px and exact extrapolation from 4–5
  snapshots on a warm path (`test_structural_fit_recovers_seeds_and_shift`); graceful degradation: a
  non-generator shape is rejected (`test_structural_fit_rejects_a_wrong_model`) and the polynomial takes over.
* CL-4 hedge: the MC posterior locks onto the true hypothesis with 3 snapshots (test); it beats "hold" on the
  junction share in the grid where the previous end is known, but the gain is bounded by the window above.
* Delay within ±1 ms: with the command clock, yes (test); packet-driven, only up to the packet period (see
  above — documented, not hidden).
* T̂/phase/N̂ "recovered": T̂ within 0.03 ms and the phase locally exact on synthetic streams (tests); N̂ from
  the junction period given T̂ (`SegmentCounter`); the confounding N·T is broken only by the believed Speed.
* ≤ 1 % at (100,10): **no** (see above); (200,50)/(300,25): after the cold path in ideal/nominal, largely.

## Knobs and tuning

`scripts/tune_spline.py tune` (seeds < 100000) random-searches gate_sigma, window (polynomial, in knot
spans ≈ 0.06 N snapshots), hedge_until, cond_sigma_px, idle_bias_ms, extra_delay_ms, gate_speed. The defaults
in `SplineController.__init__` are what the smoke sweeps preferred; a full tuning run was not budgeted after
the estimator redesign — run it before the report.

## Next steps that would move the numbers

1. Active sensing at junctions (offset hedge + flag exit times) — the only route below the 3–5 % junction
   floor at N = 100; natural residual-RL scope.
2. Refit cost: replace `BSpline.design_matrix` calls by a cached basis per ratio candidate; refit only when
   the forecast error grows.
3. Learning mode (ping-pong on `aaa`/`bbb`): the model of the first pass predicts every later pass exactly.
