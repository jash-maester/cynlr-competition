# The post-junction blind window and active sensing with the fresh flags (2026-09-25)

**Question.** After a junction the green heads for three new random seeds (SPEC §2). The packet's green is a snapshot
36–72 ms old (§5), but its error flags `ex, ey` are fresh: they score the current green against the blue we are
commanding. How much of the error is caused by this blind window? Is it an information limit, and can a policy
use the flags to beat that limit?

**Setup.** Profile `nominal`, cells (speed, size) = (100, 10) [2T = 45.6 px, 298 ticks/path] and (200, 50)
[2T = 37.6 px, 598 ticks/path], 5.5 ms command clock with in-flight guard 1 (as in `eval_grid`). 241 paths per run.
Path 0 is the cold start from (0, 0), so it is left out and **every statistic covers 240 junctions**. Eval seeds are
100000 and 100001, and every policy sees the same paths. All knobs were chosen on dev seed 5000 (41 paths) before
the eval run. 95 % CIs are percentile bootstraps over paths or junctions. Differences are paired on the same paths.
Code: `chase/analysis/{particles,study,blind_window}.py` and `scripts/study_active_sensing.py` (`run`, then
`analyze`). Raw runs are in `runs/active_sensing/`; numbers are in `reports/results/active_sensing.json`.

## Method

* **Instrumented twin** (`StudyTwin`, `chase/sim` untouched). It logs every scored tick and every delivered
  packet, together with where the packet came from: the path and tick its stale snapshot shows, and the path, tick
  and scored blue its flags belong to. `tests/analysis/test_study.py` checks this attribution packet by packet.
* **Junction policies.** `lead` runs everywhere except ticks 0–39 of each new path, where the command comes from
  `hold` (previous end point p0), `passive` (max P(inside) under the snapshot-only posterior), `greedy` (same under
  the snapshot + flag posterior), `infogain` (greedy + λ·MI of this tick's flag pair, λ = 0.05), `voi` (one-step
  value-of-information lookahead, below) or `oracle` (the true green, inside the window only). These policies get
  **junction-oracle information**: p0, N, the tick schedule, and which tick and blue each packet's flags and snapshot
  belong to — what a timing-locked client can know (the spline controller predicts the path end to ≈ 10 ms), and
  nothing about the new seeds; `lead` gets none of it. The window is 40 ticks, not 20, because lead only re-locks at
  r ≈ 19 (below): with 20, handing back to an unlocked lead costs +0.9 misses/junction (sensitivity rows).
* **Particle filter** (`JunctionPF`). S = 2048 seed triplets are drawn from the SPEC §2 prior: p0 plus 3 uniform
  seeds in the inset rectangle. **Exact fast replica:** the centripetal parameters of the ramp depend only on the
  two segment-length fractions f0 and f1. Given those, the LS cubic B-spline is linear in the seeds, so the first
  48 drawn greens are `H(f0, f1)·seeds`. `H` is tabulated once per N on a 129² grid. The replica matches
  `chase.sim.path` to ≤ 0.13 px, and a 4096-particle bank costs about 20–40 ms instead of about 800 ms. A snapshot
  of tick k gets a Gaussian likelihood. A flag pair gets the app's rule per axis: flag iff
  |(Pg+Sg)/2 − (Pb+Sb)/2| > T, which is |Pg − c| > 2T with c = Pb − Sg + Sb. With σ = ε = 0 this is bit-identical
  to `bounds.flags` (tested). In use it is smoothed by Φ(·/σ_k) plus a lapse ε = 0.01, with
  σ_k = max(1, κ·sd_k·ESS^(−1/6)) and κ = 1, because the true seeds are never in the bank. The chosen target
  maximises P(inside) on a coarse-to-fine integer grid. With the hard rule the flag pair is a deterministic function
  of the particle, so the MI term is just the entropy of the predicted flag outcome. `voi` scores 17 shifts of the
  greedy target as P(in now) + γ·Σ_o max_c′ P(in at k+2 | flag outcome o), with γ = 1. Here k+2 is the first tick
  the flag can inform.
* **Information-limited bound** (offline, on the lead run's packet log). For every tick k < 40 we take the target
  that is Bayes-optimal (max posterior P(inside)) under the information received by t_k − 0.5 ms, and score it
  against the true green (S = 4096). Variants: **prior** (no information after the junction); **snapshot-only**
  (+ every stale snapshot of the new path that has arrived; snapshots do not depend on our actions, so per-tick Bayes
  decisions are optimal and this is the limit for any controller that ignores the flags); **fresh ceiling** (+ the
  exact green of every tick whose flags have arrived; a flag pair is a 2-bit function of that green, so nothing using
  the flags can do better). The posterior is calibrated: expected misses 3.33 vs 3.40 realised, 1.13 vs 1.16.

## 1. Anatomy of the blind window (lead, 240 junctions per cell)

| | (100, 10) | (200, 50) |
|---|---|---|
| first snapshot of the new path reaches the client, ms after tick 0 (p5/50/95) | 41 / 59 / 76 (≈ 7 / 11 / 14 ticks) | 41 / 59 / 77 |
| … and it shows tick (p5/50/95) | 0 / 3 / 6 | 0 / 3 / 6 |
| first fresh flag of the new path (p5/50/95) | 0.4 / 3.6 / 6.3 ms | 0.4 / 3.2 / 6.2 ms |
| lead re-lock (first r with 10 inside ticks in a row), p25/50/75/90 | 13 / 19 / 21 / 23 | 10 / 18 / 21 / 23 |
| lead misses in ticks 0–39 / junction [CI] | 13.4 [12.7, 14.2] | 10.4 [9.6, 11.1] |
| misses in the 10 ticks before a junction | 0.18 | 0.04 |
| share of all flagged ticks in ticks 0–39 (0–19) | 51 % (48 %) | 90 % (82 %) |
| lead Error %: total → outside the window | 8.79 → 4.29 | 1.93 → 0.20 |
| **bound, prior only**: misses/junction | 29.3 | 22.3 |
| **bound, snapshot-only**: misses/junction [CI] (≙ Error %) | **3.40 [3.04, 3.76] (1.14 %)** | **1.16 [0.95, 1.40] (0.19 %)** |
| **bound, fresh ceiling** | 0.00 | 0.00 |

Lead's window loss is mostly its own doing, not an information limit. For 7–14 ticks it keeps extrapolating the
old velocity, then it restarts and needs a second snapshot, 39 ms later. The flag rate peaks at 0.9 (100, 10) and
0.73 (200, 50) (`as_error_vs_tick.png`). Without flags, **3.4 (100, 10) and 1.2 (200, 50) misses per junction
cannot be avoided**. They fall at ticks ≈ 5–15: the box has run out, but the first snapshot has not arrived (or has
arrived but not yet been used). The fresh ceiling is 0, so every one of those misses is in principle recoverable
from information that arrives in time.

## 2. What the flags reveal: policies on full paths (240 paths per cell)

| policy | (100,10) Error % [CI] | Δ vs lead [CI] | misses/junction, ticks 0–39 [CI] | (200,50) Error % [CI] | Δ vs lead [CI] | misses/junction [CI] | pass < 1 % (200,50) |
|---|---|---|---|---|---|---|---|
| lead | 8.79 [8.12, 9.45] | — | 13.41 [12.67, 14.17] | 1.93 [1.79, 2.08] | — | 10.36 [9.61, 11.12] | 21 % |
| hold at p0 | 15.25 | +6.47 | 32.3 | 4.40 | +2.47 | 25.1 | 11 % |
| passive (snapshots) | 5.74 [5.07, 6.43] | −3.05 [−3.31, −2.78] | 3.99 [3.61, 4.39] | 0.42 [0.34, 0.49] | −1.52 [−1.67, −1.38] | 1.28 [1.04, 1.52] | 81 % |
| **greedy (+ flags)** | **5.01** [4.38, 5.65] | −3.78 [−4.05, −3.51] | **1.81** [1.62, 2.02] | **0.34** [0.28, 0.40] | −1.59 [−1.74, −1.46] | **0.83** [0.69, 0.97] | 86 % |
| infogain λ = 0.05 | 4.99 [4.36, 5.63] | −3.79 | 1.76 [1.56, 1.97] | 0.34 [0.28, 0.40] | −1.60 | 0.82 [0.68, 0.96] | 86 % |
| **VOI lookahead** | **4.93** [4.31, 5.57] | −3.86 [−4.14, −3.59] | **1.57** [1.42, 1.73] | **0.33** [0.27, 0.39] | −1.61 [−1.75, −1.47] | **0.74** [0.63, 0.86] | 86 % |
| window oracle | 4.40 [3.79, 5.01] | −4.39 | 0 | 0.20 [0.15, 0.26] | −1.73 | 0 | 88 % |
| passive, window 20 | 6.04 | −2.75 | 4.88 | | | | |
| greedy, window 20 | 5.31 | −3.48 | 2.70 | | | | |

Paired effects of the flags, in misses/junction and Error % points:

| comparison | (100, 10) | (200, 50) |
|---|---|---|
| greedy − passive | **−2.18 [−2.49, −1.88]**; −0.73 [−0.84, −0.63] pp | **−0.45 [−0.62, −0.28]**; −0.075 [−0.104, −0.047] pp |
| voi − greedy | −0.24 [−0.41, −0.06]; −0.080 [−0.137, −0.021] pp | −0.09 [−0.18, +0.00]; −0.014 [−0.029, +0.001] pp |
| infogain − greedy | −0.05 [−0.10, +0.00] | −0.01 [−0.03, +0.01] |

(Every row also carries lead's ≈ 4.4 % / 0.20 % outside the window, identical across rows, so Δ isolates the window.)

**Per-command compute** (on top of lead's 0.3–0.5 ms; measured beside training jobs, load ≈ 10 on 8 cores):
greedy / passive / infogain p50 0.3–0.9 ms, p90 1.1–2.0 ms, p99 7–18 ms (load spikes); the greedy (100, 10) rerun on a
quieter machine gave 0.18 / 0.54 / 0.69 ms. voi: p50 1.3–1.7 ms, p90 3.0 ms, so it is over the 2 ms budget (fewer
candidates or Q = 128 would fix it). A flag/snapshot update costs 0.2–0.4 ms (p50). The particle bank costs 17–31 ms
once per junction; p0 and N are known before the path ends, so a live client builds it ahead of time.

Figures: `figures/as_error_vs_tick.png` (P(flag) vs ticks since the junction, per policy, with the snapshot-only
bound), `figures/as_posterior_spread.png` (median posterior sd at the scored tick), `figures/as_worked_junction.png`.

## 3. Conclusions for the report ("why RL")

1. **Most of the junction error is policy-limited, not information-limited.** A Bayes hedge over the seed prior
   using snapshots only cuts lead's window loss from 13.4 to 4.0 misses/junction at (100, 10), and from 10.4 to 1.3
   at (200, 50). Error % falls from 8.79 to 5.74 and from 1.93 to 0.42, and the pass rate at (200, 50) rises from
   21 % to 81 %. The only inputs are p0, N and the tick clock. That is structure, not learning, and it is the
   largest single gain available.
2. **The flags carry real, exploitable information, but only a moderate amount.** Snapshots alone cannot avoid
   3.4 and 1.2 misses per junction. A greedy filter that just conditions on the flags produced by its own commands
   beats that limit: it cuts passive's window misses by 55 % (100, 10) and 35 % (200, 50). That is −0.73 pp and
   −0.075 pp Error %, both with CIs far from 0. Most of this comes "for free", from the green naturally leaving the
   box. Figure `as_worked_junction.png` shows the mechanism: the flags at k ≈ 7–8 say the green has left the box
   vertically but not in which direction, which splits the posterior into two lobes about 115 px apart. Before any
   snapshot of the new path arrives, the box has already moved onto the right lobe.
3. **Deliberate probing adds little.** An informative flag bit costs a probable miss, because a flag is a miss.
   So the MI-weighted policy is indistinguishable from greedy at λ ≤ 0.05 and worse on dev at λ = 0.1 (2.8 vs 2.0
   misses/junction) and λ = 0.3 (8.8). The proper one-step VOI lookahead gains a significant but small −0.24 misses/junction (−0.08 pp) at (100, 10),
   and at (200, 50) its CI touches 0. What is left after VOI is 1.6 and 0.7 misses/junction, against a fresh
   ceiling of 0. That gap is the value of fully fresh positions, which 2 bits per tick cannot deliver.
4. **At (100, 10) the junction is no longer the bottleneck once it is handled.** The remaining 4.4 % is lead's
   mid-path forecast error: 49 % of its misses lie outside ticks 0–39. A structural path model, not active sensing,
   is what moves that number.

**Implications for the SAC design (concrete changes):**
* **Observation.** Add (a) the predicted ticks until the path end, from N̂ and the tick clock — the current
  `steps_since_junction` fires on a snapshot jump, 7–14 ticks too late to act on; (b) p0 relative to the newest
  green; (c) the last 8 flag pairs, each with its scored blue's offset from p0 or the prediction — today only the
  current `ex, ey` and a flag fraction are observed, which cannot carry the flag-conditioned posterior; (d) a posterior
  summary from this filter: greedy target − p0, P(in), sd at the next tick, number of snapshots and flags used.
* **Base action.** Make the junction filter's `greedy` target the base inside the window (lead elsewhere) and train
  the residual on top of it. That base alone removes 86 % (100, 10) and 92 % (200, 50) of lead's window misses.
  SAC is then left with the ≤ 0.24 misses/junction of probing value plus the mid-path residual, instead of having to
  rediscover a Bayes hedge over the seed prior from raw packets.
* **Reward and horizon.** γ = 0.99 is about 100 commands (0.55 s), enough to cover the 2-tick flag latency and the
  ≈ 15-tick payoff of a probe; the fix needed is n-step ≥ 3–5, because with n = 1 the credit for a probe has to
  survive 2–10 bootstrap backups. The shaping term λ(dx² + dy²)/(2T)² penalises being off-centre, which actively
  discourages probing: set it to 0 inside the window, or anneal it. Even with these changes the achievable RL gain from active sensing is small (≤ 0.08 pp here). The report should
    present flag use as a real but bounded effect. **The "why RL" argument rests on points 1 and 2**, which are a
    belief-state problem, **not on learned probing**.

**Caveats.** The junction policies get oracle timing and alignment (which tick and blue each flag belongs to); a live
client must estimate these, and a ±1-tick alignment error would blur the flag likelihood (ε covers only part of it).
Nominal profile only, not `harsh`. The SAC residual was not re-run in this harness (`chase/envs` was being edited).
The window oracle is an oracle only in ticks 0–39. Pass rates at (100, 10) stay ≤ 28 % even with the window oracle,
because of the mid-path error.
