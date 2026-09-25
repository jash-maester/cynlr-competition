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
| jpf inside the training env | 4.01 | 3.08 | 9.80 | env route ≈ 2 pp more pessimistic (guard study) |
| residual SAC on jpf (env route) | 4.26–4.40 | 5.42–7.22 | 10.27–10.57 | worse than its base |
| oracle | 2.07 | 1.17 | 4.87 | even perfect knowledge misses under these stalls |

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
| blend-gate SAC (overnight) | *hypothesis:* learns to fall back to lead when jpf's clock is unreliable | *to be measured* (§6) |

## 5. Sim-to-real stress test (overnight noise sweep)

<!-- filled overnight from reports/results/autoresearch/sweep1.md -->

## 6. Overnight SAC waves

<!-- filled overnight from reports/results/autoresearch/wave1.md, wave2.md -->

## 7. Recommendation

<!-- written at the end of the night -->
