# Comparative study: every approach tried, where it wins, and why

All numbers: digital twin, 5.5 ms client command clock with the in-flight guard unless noted, mean **Error %** per
path (the app's metric; target < 1 %) with the share of paths under 1 % ("pass") where available. 96 held-out
paths per cell unless noted; methods on the same cell see the same paths (paired). Sources are named per table.
The overnight experiments (noise sweep, wave-1/2 SAC) are in §5–§6 and `reports/AUTORESEARCH_LOG.md`.

---

## 1. The contenders

```
                         ┌───────────────────────── classical (no learning) ─────────────────────────┐
  echo ─► lead ─► poly / abg / Kalman CA·CJ / IMM ─► spline (exact path model) ─► hedge ─► jpf
  copy    velocity   smoother or model-based      invert the generator     Bayes hedge  particle filter
  stale   lead       forecasters                   after ~5 snapshots       at junctions over next path
  green                                                                                  + fresh flags
                         └─────────────────────────────────────────────────────────────────────────────┘
                         ┌──────────────────────────── RL (SAC, pure PyTorch) ────────────────────────────┐
  pure SAC ─► residual SAC on lead ─► + delay-aware layers ─► residual SAC on jpf ─► blend-gate SAC (lead↔jpf)
  learns the   bounded correction    d̂ features, aux head,     same, better base,     learns WHEN to trust
  whole lead   to a classical base   n-step proxy reward       cell+profile mixing    the structured filter
                         └──────────────────────────────────────────────────────────────────────────────────┘
  oracle: knows the future path and exact landing tick (upper bound of the twin)
```

## 2. Scoreboard (nominal timing)

| Approach | Type | (200, 50) default | (300, 25) | (100, 10) | Source |
|---|---|---|---|---|---|
| echo (copy the packet's green) | classical | 39.1 | 39.7 | 65.3 | classical.md |
| **lead** (finite-difference velocity lead) | classical | 1.74 (28 %) | 1.42 (30 %) | 9.71 (3 %) | wf4c.md |
| poly / abg / Kalman CA / IMM | classical | 1.99 / 2.03 / 2.99 / 3.67 | 1.33 / 1.24 / 2.01 / 2.31 | 9.3 / 16.1 / 10.2 / 10.6 | classical.md (32 paths) |
| spline (exact generator inversion) | classical | 16.5 | 8.4 | 30.8 | classical.md |
| hedge (Monte-Carlo junction hedge) | classical | 1.94 (47 %) | 2.9 | 12.4 | wf4.md |
| **jpf** (junction particle filter) | classical | **0.85–1.05** (57–66 %) | 0.70–0.86 (68–76 %) | 8.14–9.62 | wf4c.md |
| pure SAC (trained on (200, 50)) | RL | 1.28–1.30 (36 %) | 2.10 (off-cell) | 19.9 (off-cell) | wf4, wf4b |
| residual SAC on lead (trained per cell) | RL | 1.50 ± 0.06 (33 %, 3 seeds) | 1.54 (off-cell) | 6.71 (5 %) | wf4b |
| + delay features / + aux head | RL | 1.41 / 1.45 | — | 7.20 / 6.46 | ablations.md (1 seed) |
| proxy reward + 3-step returns | RL | 1.60 | — | 7.74 | ablations.md |
| residual SAC on lead, cell+profile mix | RL | 1.59 | 1.29 | 8.34 | wf4c |
| **residual SAC on jpf**, cell+profile mix | RL | 0.96–1.11 (59–61 %) | **0.63**–0.76 (71–78 %) | **6.37**–7.25 | wf4c (2 seeds) |
| oracle | bound | 0.00 | 0.00 | 0.00 | wf4c |

## 3. Scoreboard (harsh timing: stalls 0.5 % × 10–60 ms, slow RX loop, jitter, 1 % packet effects)

| Approach | (200, 50) | (300, 25) | (100, 10) | Note |
|---|---|---|---|---|
| lead (client route) | 2.31 | 2.14 | **4.96** | harsh-tuned knobs in these rows |
| jpf (client route) | **2.19** | **1.93** | 6.34 | junction clock hurt by stalls |
| jpf inside the training env | ~~4.01~~ | ~~3.08~~ | ~~9.80~~ | **invalid**: fixed clip-box bug (see note) |
| residual SAC on jpf (env route) | ~~4.26–4.40~~ | ~~5.42–7.22~~ | ~~10.27–10.57~~ | **invalid** (same bug) |
| oracle (env route) | ~~2.07~~ | ~~1.17~~ | ~~4.87~~ | **invalid** (same bug); after the fix ≈ 0 % |

> Note (03:35): the environment clipped commands to a fixed nominal-pane box; `harsh` randomises the pane width, so on wide panes the blue got stuck at the box edge. Fixed in env and live SAC (`chase/envs/NOTES_harsh_anomaly.md`). The client-route rows (lead, jpf) were never affected. Robustness is judged on the nominal-pane sweep profiles in §5–§6 instead.

## 4. Why each approach wins or loses

| Approach | Wins because | Loses because |
|---|---|---|
| echo | — | the packet's green is 36–72 ms old: always behind |
| lead | simple, fast, low variance; mid-path forecasts are good enough for wide boxes | blind for ~100 ms after every junction (keeps aiming along the old path) |
| Kalman / IMM / poly / abg | principled smoothing | the error is not noise but *unseen new paths*; better smoothing doesn't help at junctions; jerk models amplify timing noise |
| spline (exact inversion) | exact once locked | locks only after ~5 snapshots (after the damage); fragile tick-index identification; too slow for the 5.5 ms clock |
| hedge | right idea (Bayes over the next path) | expensive, too slow for the clock, heavy tail |
| **jpf** | uses the *recovered generation rule* as a prior; hedges across candidate new paths; conditions on fresh flags; cheap enough (≤ 1 ms) | needs to predict *when* the junction happens; UI stalls break that prediction |
| pure SAC | learns a cell-specific forecaster end-to-end; best RL result on its training cell | does not transfer across cells; must rediscover the lead from scratch |
| residual SAC on lead | safe (zero-init = base), learns a real correction (−3 pp at (100, 10)) | limited by its base's blindness at junctions |
| delay-aware layers | — | the delay is already well estimated by the base; no measurable gain |
| proxy reward + n-step | needs no twin ground truth | noisier credit than the aligned reward: worse on both cells |
| residual SAC on jpf | best nominal results at (300, 25) and (100, 10) | slightly worse than jpf at (200, 50); does not generalise to stall-heavy timing |
| **jpf_sa** (stall-aware jpf, overnight) | detects stalls from packets and shifts the junction clock: best classical under 10–60 ms stalls at N ≥ 200 (§6) | detection recall only 0.5–0.65; hurts at N = 100 (false alarms at slow per-tick motion); no help under extreme stalls |
| **blend-gate SAC** (overnight) | learns how much to trust jpf vs lead; best at N = 100 (−1.3 pp vs jpf on average, 3 seeds) | at N ≥ 200 it hovers near its base; cannot rescue a confidently wrong junction clock (extreme stalls) |
| residual SAC on jpf_sa (overnight) | best of all methods under relaxed stalls (1.34 % at (200, 50)) | inherits jpf_sa's weaknesses at N = 100 and under extreme stalls; 1 seed so far |
| pure SAC with broad randomisation (overnight) | no junction clock → the only method that survives extreme stalls (≈ 2.7 % vs ≈ 5.5 %) | brittle outside its training mixture (7–8 % under `realistic` at (200, 50)) |

## 5. Sim-to-real stress test (overnight noise sweep)

Each profile is the nominal profile with **one factor changed** (`s_*` = UI-thread stalls, `f_*` = other factors),
plus a combined `realistic` Windows-laptop guess. 64 paths per cell, every method with nominal-tuned knobs
(a deployed client cannot know its timing). Source: `reports/results/autoresearch/sweep1.md`.

**Stall axis at the default cell (200, 50)** — mean Error % (pass %):

| UI stalls | lead | jpf | SAC on jpf | pure SAC | oracle |
|---|---|---|---|---|---|
| none | 1.65 (28) | **0.43 (89)** | 0.59 (78) | 1.42 (27) | 0 |
| tight: 10–20 ms @ 0.1 % | 1.76 (23) | 0.81 (72) | **0.61 (75)** | 1.38 (31) | 0 |
| nominal: 10–40 ms @ 0.1 % | 1.85 (25) | **0.96 (61)** | 1.19 (59) | 1.40 (30) | 0 |
| relaxed: 10–60 ms @ 0.3 % | 2.53 (16) | 2.35 (30) | 1.76 (41) | **1.75 (22)** | 0 |
| heavy: 10–60 ms @ 0.5 % | 2.65 (12) | 2.63 (17) | 2.58 (25) | **1.78 (25)** | 0 |
| extreme: 40–100 ms @ 1 % | 5.48 (2) | 5.46 (3) | 5.36 (6) | **4.02 (11)** | 0 |

**Other factors at (200, 50)** (stalls nominal):

| factor | lead | jpf | SAC on jpf | pure SAC |
|---|---|---|---|---|
| clock jitter σ 1 ms | 2.08 | 1.51 | **1.35** | 2.14 |
| RX loop 6–8 ms (slower than the clock) | 2.02 | 1.17 | **1.12** | 5.28 |
| UI tick 7–9 ms (slower green) | 0.90 | **0.24** | 0.38 | 0.70 |
| 1 % packet / command loss | 1.99 | 1.08 | **0.99** | 2.45 |
| ±1 px observation noise | 2.33 | **1.25** | 1.64 | 14.81 |
| 1–15 ms network hop | 2.85 | **1.96** | 2.83 | 10.82 |
| client compute spikes | 1.85 | 0.96 | **0.80** | 1.59 |
| **realistic (combined)** | 3.26 | **2.24** | 2.73 | 19.24 |

**What the sweep says**

1. **The nominal profile is optimistic in one specific way: UI stalls.** Everything the sub-1 % result rests on
   (`jpf`'s junction hedge) depends on predicting *when* the next path starts. A stall freezes the green for
   10–60 ms while the client keeps extrapolating and `jpf`'s clock keeps counting, so its junction window lands in
   the wrong place. With stalls of 10–60 ms at ≥ 0.3 % (plausible on a busy Windows laptop), `jpf`'s advantage over
   `lead` disappears at (200, 50). The oracle stays at 0 %, so this is recoverable information, not physics.
2. **The other factors are second-order**, except a network hop (1–15 ms) and observation noise, which hurt
   everything at the tighter (300, 25) box.
3. **SAC on `jpf` is the most robust at mild-to-moderate noise** (tight stalls, jitter, slow RX, packet loss, spikes)
   and clearly beats `jpf` under relaxed stalls (1.76 vs 2.35), but it too loses its edge under heavy stalls.
4. **Pure SAC is the least stall-sensitive** at (200, 50) — it never learned to rely on a junction clock — but it is
   brittle to anything it never saw (it was trained on nominal only): observation noise, network, the combined
   profile (15–49 %). That is a domain-randomisation problem, which wave 1 addresses.
5. Consequence for the Windows day: **measure the UI-stall distribution first** (`scripts/sysid.py passive`). If
   stalls are ≤ 10–40 ms at ~0.1 %, expect the nominal numbers; if they are 10–60 ms at ≥ 0.3 %, expect ~2–2.5 %.

## 6. Overnight SAC waves

### Wave 1 (23:41 → 02:05): can broad domain randomisation make SAC robust?

Three SAC variants, all trained under a broad noise mixture (nominal 0.25, realistic 0.2, stall-relaxed 0.15,
stall-heavy 0.1, slow RX 0.1, jitter / loss / spikes / harsh 0.05 each) across the three cells, 2 h 20 min each
(≈ 0.72–0.83 M steps): **residual on jpf** (2 seeds), **blend-gate** (2 seeds; a third action g blends lead ↔ jpf),
**pure SAC** (1 seed). Evaluated on 7 profiles × 3 cells, 64 paths, paired with the classical controllers
(`reports/results/autoresearch/wave1.md`). Also evaluated: `jpf_sa`, the stall-aware `jpf` built the same night.

Mean Error %, (200, 50):

| profile | lead | jpf | **jpf_sa** | residual s0 / s1 | blend s0 / s1 | pure (DR) |
|---|---|---|---|---|---|---|
| s_nominal | 1.85 | 0.96 | **0.79** | 0.86 / 0.97 | 1.06 / 1.09 | 1.48 |
| s_relaxed | 2.53 | 2.35 | 1.65 | 2.36 / 2.48 | 1.99 / 2.11 | **1.62** |
| s_heavy | 2.65 | 2.63 | 2.00 | 2.94 / 2.68 | 2.83 / 2.78 | **1.91** |
| s_extreme | 5.48 | 5.46 | 5.48 | 5.63 / 5.29 | 5.85 / 6.17 | **2.67** |
| f_rxslow | 2.02 | 1.17 | **0.97** | 1.11 / 1.07 | 1.23 / 1.18 | 1.79 |
| realistic | 3.26 | **2.24** | 2.46 | 2.76 / 4.92 | 3.20 / 2.66 | 8.14 |

Mean Error %, (100, 10) — the hardest wide cell:

| profile | lead | jpf | jpf_sa | residual s0 / s1 | blend s0 / s1 | pure (DR) |
|---|---|---|---|---|---|---|
| s_nominal | 9.44 | 9.05 | 10.66 | 7.40 / 6.49 | 7.44 / **6.17** | 8.39 |
| s_relaxed | 10.74 | 10.67 | 11.74 | 9.60 / 10.77 | **8.02** / 8.80 | 9.46 |
| s_heavy | 11.89 | 12.33 | 13.11 | 11.09 / 11.22 | 11.11 / **9.23** | 9.82 |
| f_rxslow | 9.95 | 9.20 | 11.50 | 10.51 / 9.49 | 7.93 / **7.61** | 11.46 |
| realistic | 12.21 | 12.41 | 13.77 | 11.23 / 10.88 | 10.10 / **10.08** | 12.08 |

**Reading wave 1**

- **Where the structured filter is weak (fast motion, tiny green, N = 100), SAC wins clearly**: the blend-gate SAC
  cuts 2–3 pp off `jpf` on every stall level and under the combined profile.
- **Where the structured filter is strong (N ≥ 200), the classical stall-aware `jpf_sa` wins most profiles**, and
  the SAC variants sit between `jpf` and `jpf_sa`.
- **Pure SAC is by far the most robust to UI stalls** (extreme stalls: 2.67 % vs 5.5 % for everything else at
  (200, 50)): with no junction clock to break, it degrades gracefully. Its weakness is anything outside its
  training mixture (8.1 % under `realistic`).
- The harsh profile was excluded from the verdict: in the training-environment route it produces occasional
  catastrophic paths even for the oracle (under investigation; `chase/envs/NOTES_harsh_anomaly.md`).

### Wave 2 (03:05 → 05:30): combine the winners

Wave 1 said: SAC wins at N = 100; the stall-aware classical `jpf_sa` wins at N ≥ 200; pure SAC survives extreme stalls.
Wave 2 therefore trained SAC **on top of `jpf_sa`** (blend-gate × 2 seeds, residual × 1, both with stall features),
a broader-randomised pure SAC, and a third blend-on-`jpf` seed. Training mix: `harsh` removed (clip-box bug), ±1 px
observation noise and a network hop added. Same 64 paths per cell as wave 1 (`reports/results/autoresearch/wave2.md`).

**Average Error % over the 6 noise profiles** (s_nominal, s_relaxed, s_heavy, s_extreme, f_rxslow, realistic):

| method | seeds | (200, 50) | (300, 25) | (100, 10) |
|---|---|---|---|---|
| lead | — | 2.96 | 2.39 | 11.34 |
| jpf | — | 2.47 | 2.07 | 11.28 |
| **jpf_sa** (classical, stall-aware) | — | **2.23** | 1.62 | 13.03 |
| residual SAC on jpf | 2 | 2.76 | 2.03 | 10.83 |
| **blend-gate SAC on jpf** | 3 | 2.58 | 1.99 | **10.02** |
| blend-gate SAC on jpf_sa | 2 | 2.55 | 1.98 | 10.76 |
| residual SAC on jpf_sa | 1 | 2.63 | 1.77 | 11.84 |
| **pure SAC** (wave 1 / wave 2) | 1 / 1 | 2.93 / 2.73 | **1.61** / 1.68 | 10.71 / 10.55 |

**Per-profile highlights**

- *Relaxed stalls (10–60 ms @ 0.3 %):* residual SAC on `jpf_sa` is the best method of all: 1.34 % at (200, 50) (vs
  `jpf_sa` 1.65, `jpf` 2.35) and 1.02 % at (300, 25).
- *Extreme stalls (40–100 ms @ 1 %):* pure SAC ≈ 2.7 % everywhere at N ≥ 200; every `jpf`-based method, classical or
  SAC, sits at 5–6.7 %. The junction clock is the single point of failure.
- *(100, 10):* the blend-gate SAC is best on 4 of 6 profiles and 1.3 pp better than `jpf` on average.
- *`realistic` at (200, 50):* classical `jpf` (2.24) stays best; pure SAC is poor there (7.0–8.1).

**What wave 2 taught**

1. A better base still gives a better residual where the base's assumption holds (relaxed stalls).
2. Stacking SAC on a stall-aware base did *not* fix extreme stalls: the policy cannot undo a base that is
   confidently wrong about when the path ends. The method that survives extreme stalls is the one that never
   relied on that clock (pure SAC).
3. The learned gate helps most where it is needed most (N = 100); at N ≥ 200 it hovers near the base.

### Wave 3 (05:45 → 08:35): seeds, and the final table

Extra seeds so every main SAC variant has 3–4 (`reports/results/autoresearch/wave3.md`; same 64 paths per cell as
waves 1–2, so all rows are paired). **Mean ± sd across training seeds**, Error %:

**(200, 50)** — the app's default cell

| method (seeds) | s_nominal | s_relaxed | s_heavy | s_extreme | f_rxslow | realistic | avg |
|---|---|---|---|---|---|---|---|
| lead | 1.85 | 2.53 | 2.65 | 5.48 | 2.02 | 3.26 | 2.96 |
| jpf | 0.96 | 2.35 | 2.63 | 5.46 | 1.17 | **2.24** | 2.47 |
| **jpf_sa** | **0.79** | 1.65 | 2.00 | 5.48 | **0.97** | 2.46 | **2.23** |
| residual SAC on jpf (2) | 0.92 ± .05 | 2.42 ± .06 | 2.81 ± .13 | 5.46 ± .17 | 1.09 ± .02 | 3.84 ± 1.08 | 2.76 ± .14 |
| blend-gate SAC on jpf (4) | 0.96 ± .11 | 1.89 ± .17 | 2.77 ± .18 | 5.67 ± .37 | 1.23 ± .06 | 2.87 ± .21 | 2.56 ± .13 |
| blend-gate SAC on jpf_sa (3) | 0.86 ± .04 | 1.70 ± .14 | 2.06 ± .23 | 6.02 ± .78 | 1.30 ± .11 | 2.73 ± .08 | 2.44 ± .21 |
| **residual SAC on jpf_sa (3)** | 0.92 ± .05 | **1.33 ± .08** | 2.14 ± .14 | 6.37 ± .25 | 1.22 ± .04 | 3.41 ± .25 | 2.56 ± .05 |
| **pure SAC (3)** | 1.47 ± .06 | 1.58 ± .06 | **1.82 ± .08** | **2.78 ± .14** | 1.70 ± .06 | 7.82 ± .57 | 2.86 ± .09 |

**(300, 25)**

| method (seeds) | s_nominal | s_relaxed | s_heavy | s_extreme | f_rxslow | realistic | avg |
|---|---|---|---|---|---|---|---|
| jpf | 1.22 | 1.68 | 2.33 | 5.18 | 0.92 | 1.10 | 2.07 |
| **jpf_sa** | **0.64** | 1.20 | **1.51** | 4.87 | **0.75** | **0.78** | **1.62** |
| blend-gate SAC on jpf_sa (3) | 0.88 ± .29 | 1.21 ± .08 | 2.01 ± .31 | 5.49 ± .24 | 1.03 ± .07 | 0.88 ± .11 | 1.92 ± .14 |
| residual SAC on jpf_sa (3) | **0.64 ± .03** | **1.05 ± .04** | 1.61 ± .04 | 5.46 ± .27 | 0.97 ± .10 | 0.90 ± .17 | 1.77 ± .01 |
| pure SAC (3) | 1.24 ± .03 | 1.43 ± .03 | 1.57 ± .05 | **3.25 ± .37** | 1.51 ± .04 | 1.11 ± .03 | 1.68 ± .06 |

**(100, 10)** — fast motion, tiny target

| method (seeds) | s_nominal | s_relaxed | s_heavy | s_extreme | f_rxslow | realistic | avg |
|---|---|---|---|---|---|---|---|
| lead | 9.44 | 10.74 | 11.89 | **13.83** | 9.95 | 12.21 | 11.34 |
| jpf | 9.05 | 10.67 | 12.33 | 14.01 | 9.20 | 12.41 | 11.28 |
| **blend-gate SAC on jpf (4)** | **7.03 ± .89** | **8.88 ± .60** | 10.50 ± .77 | 16.24 ± 1.00 | **8.33 ± .58** | **10.10 ± .58** | **10.18 ± .48** |
| blend-gate SAC on jpf_sa (3) | 7.16 ± .57 | 10.01 ± .60 | 9.91 ± 1.40 | 17.59 ± .68 | 8.85 ± .26 | 11.08 ± .69 | 10.76 ± .12 |
| pure SAC (3) | 8.87 ± .36 | 9.51 ± .10 | **9.92 ± .38** | 13.52 ± .76 | 11.18 ± .20 | 11.56 ± .39 | 10.76 ± .19 |

**The seeds confirm the wave-2 picture:** the differences that matter (residual on `jpf_sa` under relaxed stalls,
pure SAC under heavy/extreme stalls, blend-gate at N = 100) are several seed-sds wide; the averages at N ≥ 200 between
the SAC variants are not.

## 7. Recommendation (final, 3–4 seeds per SAC variant)

```
                               measure UI stalls on Windows (sysid passive)
                                              │
               ┌──────────────────────────────┼───────────────────────────────┐
     stalls ≤ 10–40 ms @ ~0.1 %      10–60 ms @ 0.2–0.5 %               ≥ 40 ms @ ≥ 1 %
       (nominal holds)               (plausible busy laptop)            (pathological)
               │                              │                               │
   N ≥ 200: jpf_sa ≈ 0.8 %          N ≥ 200: residual SAC on jpf_sa    pure SAC (≈ 2.7 %)
            or residual SAC                  (1.3–2.2 %) or jpf_sa      — the only method
            on jpf_sa (0.9 %)       N = 100: blend-gate SAC             without a junction
   N = 100: blend-gate SAC on jpf            on jpf (8–10 %)            clock to break
            (6–7 %)
```

- **The RL story (for the panel):** SAC is the right tool for the parts a hand-built model gets wrong — fast motion
  with a tiny target (−1.3 to −3 pp at N = 100), deciding when to trust the structured junction filter (blend gate),
  and surviving timing pathologies the model does not capture (pure SAC under extreme stalls). The biggest single
  improvement overall, however, came from *structure*: recovering the path-generation rule and using it as a prior
  (`jpf`). The best systems combine the two: a structured belief filter as the base, SAC on top.
- **For Windows day:** run `jpf_sa` and residual SAC on `jpf_sa` first; measure stalls; switch per the tree above.
