# NOTES — `jpf`: the deployable junction particle filter (2026-09-25)

`chase/classical/junction_pf.py`, registry `jpf` / `jpf_oracle_timing`, eval `scripts/eval_junction_pf.py`,
tests `tests/classical/test_junction_pf.py`. `lead` runs everywhere except in a window around each junction. In the
window the study's greedy filter (snapshots + the flags of our own commands) chooses the command. Every quantity the
study was given is estimated from packets. The module docstring has the details.

**What is estimated**
- Snapshot display time τ = arrival of the previous refresh − ν̂ (exact on 757/760 snapshots in ideal).
- Junction clock: P̂ = median anchor spacing (first from 2 agreeing spacings or the believed Speed), T̂ = P̂/(3N−1),
  σ_t from tracked errors; cold-start anchor, junk gate, "lost" reset.
- Particles (seeds, t0_s); p0 Rao-Blackwellised (every green is affine in p0 → per-particle Kalman), prior = old-path
  fit at t_end_s, sd ≈ 0.2·v·horizon. t0 prior: N(t̂0, σ_t) 70 % + early 15 % + 60 ms stall tail 15 %.
- Flags: per-particle tick grid, blue active at that tick (ack + d̂), duplicate (tick, blue) skipped.
- Window at t_end − 2σ_t − 2T; fallback on lead junction detection; rescue on an unexpected lead jump; hand-back at
  40 ticks or at sd < 4 px with ≥ 3 new snapshots and lead agreeing.
- Dropped after they hurt on dev seeds (< 100000): resample-move (2.26 vs 0.88 %), in-path stall detection (~4 false
  per path, error sd 6.8 > true stall sd 4.7 ticks), lead-based late-junction tests (spurious restarts).

**Eval**: 4 episodes × (24 + 1) paths per cell, seeds 100000 + 100·cell + ep, cold-start path dropped, so 96 paired
junction paths. 5.5 ms clock with the eval_grid guard (lead/jpf use lead's own in-flight count, hedge the AckGuard).
CIs are bootstrap. Misses/J are per junction in new-path ticks 0–39. Raw data: `runs/junction_pf/eval.{json,md}`.

| profile | cell | lead % | hedge % | **jpf %** [Δ vs lead, CI] | pass lead→jpf | misses/J lead→jpf | oracle-timing % (misses/J) |
|---|---|---|---|---|---|---|---|
| nominal | (200,50) | 1.86 | 3.53 | **0.84** [−1.01, −1.24…−0.78] | 21→62 % | 10.3→2.6 | 0.29 (0.9) |
| nominal | (100,10) | 8.01 | 12.27 | **5.98** [−2.02, −2.48…−1.54] | 2→12 % | 12.1→4.3 | 4.48 (1.7) |
| nominal | (300,25) | 1.38 | 2.71 | **0.54** [−0.84, −0.97…−0.71] | 36→78 % | 10.7→2.2 | 0.27 (1.1) |
| nominal | (500,100) | 1.68 | 8.36 | **1.34** [−0.35, −0.46…−0.22] | 14→49 % | 16.6→9.1 | 0.87 (4.5) |
| harsh | (200,50) | 3.04 | 14.26 | 2.86 [−0.18, −0.54…+0.19] | 34→41 % | 7.7→5.0 | 2.07 (1.6) |
| harsh | (100,10) | 12.36 | 32.00 | 13.70 [**+1.34**, +0.25…+2.41] | 1→0 % | 11.1→10.0 | 10.74 (4.7) |
| harsh | (300,25) | 1.03 | 13.13 | 0.98 [−0.05, −0.11…−0.00] | 54→60 % | 6.7→5.9 | 1.54 (1.5) |
| harsh | (500,100) | 8.47 | 19.91 | 8.26 [−0.21, −0.67…+0.22] | 0→0 % | 17.5→16.7 | 8.00 (7.1) |

p95 (nominal, lead→jpf): 3.34→2.42, 17.3→16.2, 2.56→1.59, 3.02→3.12. Relative to the study (240 paths, oracle junction
information, greedy): (200,50) 0.34 % / 0.83 misses/J and (100,10) 5.01 % / 1.81. `jpf_oracle_timing` reproduces
that: 0.29 % / 0.91 and 4.48 % / 1.73.

**Estimation errors (jpf, nominal)**: junction time prior med 1.5–5.4 ticks (p90 6–15; σ_t 3–6), posterior
0.9–1.4 ticks; p0 prior med 8–23 px, posterior 2–8 px. Harsh (100,10)/(500,100): clock lost (prior 13–19 ticks); at
(500,100) only 15 windows for 96 junctions (lead's 16 px harsh gate rarely fires at 1.2 px/tick).

**Compute** (load ≈ 7/8 cores): per command p50 0.25–0.32 ms, p99 ≤ 1.6 ms; in window p50 0.75–0.9 ms. Bank (2048)
built in 256-particle chunks before the window; per-N SplineTable (0.5–2.4 s) at `reset`.

**The gap to `jpf_oracle_timing` is the cost of estimating timing and p0, and it is most of what is left**
- Nominal: 0.3–0.5 pp at every cell; misses/J 1.1–4.6 higher.
- Oracle diagnostics on dev seeds: true timing + estimated p0 costs 0.25 pp at (200,50) and 1.3 pp at (100,10). A
  true-centre prior with σ = 3 ticks costs about the same as exact timing. So in nominal, **p0** (extrapolated ~13
  ticks past the newest snapshot: 8–25 px) and **the start-to-start period's own variability** dominate.
- UI stalls make the period vary by ±2.6–7.6 ticks (1–2.8 without stalls). Any junction clock is left with σ ≈ 3–6
  ticks. The window therefore has to hedge before the junction: 0.9–2.3 misses in the last 20 old-path ticks, against
  0–0.4 for lead.
- Harsh: stalls add 70–280 ms/path (period sd 5–17 ticks); the clock cannot anchor, jpf ≈ lead or worse — (100,10)
  significantly worse, from windows on lead false alarms and mistimed windows.
- Oracle timing itself still leaves 1.5–7 misses/J in harsh. At harsh (300,25) it is even worse than lead (+0.5 pp),
  on long-tail paths.

**Follow-ups**: a stall-robust path-index tracker (StructuralFit tick verification); gate predicted windows on clock
reliability in harsh; full 2×2 p0 Jacobian (scalar H₀ shift misses 15–20 %). `jpf_*` diagnostics are SAC-ready.
