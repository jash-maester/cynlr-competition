# Overnight autoresearch log

Format: time — phase — what happened → decision. Plan and decision rules: `reports/AUTORESEARCH_PLAN.md`.

- 22:48 — setup — Jash's direction: RL (SAC) central; stress-test the sim for optimism with tighter/relaxed noise
  bounds; run autonomously overnight; document everything. `caffeinate` started (13 h).
- 22:50 — setup — Added 14 noise-sweep profiles (`configs/sim_profiles.yaml`: stall axis s_none … s_extreme,
  one-factor f_*, combined `realistic`). **Fairness fix:** controllers used *untuned defaults* for profiles without a
  tuned entry; now they fall back to nominal-tuned knobs (a client cannot know its profile). Note for the record:
  earlier harsh comparisons gave the classical controllers harsh-tuned knobs while the SAC base used nominal ones.
- 22:52 — P1 — Sweep 1 launched (294 jobs, 64 paths/cell, 6 workers). P1' agent building blend-gate SAC + broad-DR
  configs (no launch).
- 22:53 — docs — RL_FORMULATION.md and COMPARATIVE_STUDY.md (draft) committed; sweep1 at 25/294.
- 23:11 — P1' — Wave-1 variants built and dry-run (blend-gate obs 156/act 3; residual_dr 154/2; pure_dr 130/2; ~90–120 steps/s under load; 272 tests pass). Committed. Wave 1 waits for sweep1 to finish (136/294).
- 23:11 tick — sweep1 148/294; wave 1 waits for it.
- 23:42 — P1 done — **Sweep 1** (`results/autoresearch/sweep1.md`, 64 paths/cell, nominal-tuned knobs for all).
  *Hypothesis:* the twin's nominal profile is optimistic; results degrade under plausible Windows noise.
  *Result:* confirmed, and one factor dominates: **UI-thread stalls**. At (200, 50) `jpf` goes 0.43 % (no stalls) →
  0.96 (nominal 10–40 ms @0.1 %) → **2.35 (relaxed 10–60 ms @0.3 %)** → 2.63 (heavy) → 5.46 (extreme). Its advantage
  over `lead` (1.65 → 2.53 → 2.65 → 5.48) disappears once stalls reach 10–60 ms at ≥ 0.3 %. The oracle stays at 0 %,
  so the loss is *information/timing*, not physics: a stall freezes the green while the client keeps extrapolating,
  and `jpf`'s junction clock slips by the stall length. Second factor: a 1–15 ms network hop (f_net: all methods
  7–9 % at (300, 25)). Under the combined `realistic` profile nobody is below 1 % at (200, 50) (best `jpf` 2.24 %).
  SAC on `jpf` beats `jpf` under relaxed stalls at (200, 50) (1.76 vs 2.35) and on most stall levels at (100, 10);
  pure SAC (trained nominal-only) is the *least stall-sensitive* at (200, 50) (1.78 heavy, 4.02 extreme) but
  collapses under observation noise / network / the combined profile (15–49 %).
  *Decision:* stall robustness is the main research target for wave 1/2 (wave 1 already randomises over s_relaxed /
  s_heavy / realistic). Candidate classical fix to test in parallel: a **stall-aware clock** (detect a frozen snapshot
  stream, stop extrapolating, shift jpf's junction prediction by the measured stall). R4 not triggered (jpf ≈ lead
  under stalls, not worse). Wave 1 (5 runs) launched 23:41, ends ≈ 02:15.
- 23:44 — P1'' — Stall-awareness agent launched (StallDetector, lead_sa/jpf_sa, stall features for SAC; low priority). Rule R5 added: if jpf_sa helps under stalls, wave 2 builds on it.
- 01:28 — P1'' done — **Stall awareness** (`results/autoresearch/stall_aware.md`, `chase/classical/NOTES_stall.md`).
  *Hypothesis:* detecting stalls from packets and shifting `jpf`'s junction clock recovers the stall loss.
  *Result:* mechanism confirmed (the stale snapshot means most 10–60 ms stalls are over before the client can see
  them; re-anchoring `lead` with *exact* stall times changes nothing — the loss is in `jpf`'s junction clock).
  Detector recall/precision 0.5–0.65 / 0.4–0.9. `jpf_sa` vs `jpf` at (200, 50): s_nominal 0.79 vs 0.96 (ns),
  **s_relaxed 1.65 vs 2.35 (−0.70 pp, sig.)**, **s_heavy 2.00 vs 2.63 (−0.62, sig.)**, extreme and realistic ≈ flat;
  better at (300, 25) everywhere (−0.3…−0.8); **worse at (100, 10)** everywhere (+0.8…+3.4); ~+0.2 pp false-alarm cost
  without stalls. Caveat: one no-knob rule was added after seeing an eval-seed regression (documented).
  Stall features for SAC are wired (`features.stall_diag`) but carry a weak signal.
  *Decision (R5, partially met):* wave 2 may use `jpf_sa` as the base for N ≥ 200 cells; keep `jpf` for N = 100.
  Wave 1 at ~500k steps (blend-gate leads in its in-training mixed eval: 4.37 / 4.58 % vs residual 5.04 / 5.27 %,
  pure 7.74 %); ends ≈ 02:05 + final evals. Note: the 00:07–01:07 scheduler ticks did not fire while a subagent was
  running (cron only fires when idle); no work was lost.
- 01:29 — P3 armed: scripts/_p3_eval.sh waits for all train_sac processes to exit, then evaluates wave 1 (10 methods × 7 profiles × 3 cells, 64 paths) → results/autoresearch/wave1.md.
- 01:31 — prep — Wave-2 candidate `configs/sac_blend_jpf_sa.yaml` (blend on jpf_sa + stall features) dry-run OK. Waiting for wave 1 (wall cap ≈ 02:05) → P3 auto-launches.
- 02:43 — P3 done — **Wave 1** (`results/autoresearch/wave1.md`; 64 paths, 7 profiles × 3 cells).
  Final in-training (96 mixed paths): residual_dr 5.29 / 5.63 %, blend 5.42 / 5.06 %, pure_dr 7.14 % (~720–830k steps).
  *(200, 50) vs jpf on the 6 valid profiles (harsh excluded, see below):* jpf_sa better on 5/6 (0.79 nominal,
  1.65 relaxed, 2.00 heavy, 0.97 rx-slow); residual 2/6; blend 1/6 (relaxed 1.99 vs 2.35); pure_dr 3/6 and the most
  stall-robust (relaxed 1.62, heavy 1.91, **extreme 2.67 vs 5.46**) but brittle under `realistic` (8.14).
  *(100, 10):* SAC clearly best — blend s1 6.17 / 8.80 / 9.23 / 7.61 / 10.08 vs jpf 9.05 / 10.67 / 12.33 / 9.20 /
  12.41 (nominal / relaxed / heavy / rx-slow / realistic); jpf_sa is *worse* than jpf there.
  *(300, 25):* jpf_sa best on most profiles; SAC between jpf and jpf_sa.
  **Anomaly:** in `harsh` the env route has occasional catastrophic paths even for the oracle (per-path 22–62 % on
  ~15 % of paths, median 0; (300, 25) oracle mean 6.22 % vs client-route lead 1.00 %). Not the bytes-8–15 vote
  (correct in 7–8 steps). Not present in any sweep profile (oracle 0 %). ⇒ env-side failure mode under harsh
  semantics; harsh rows of the env route are unreliable until explained.
  *Decision (R2 + R5):* wave 2 = combine: blend-gate on **jpf_sa** + stall features (s0, s1: the gate can fall back
  to lead where jpf_sa hurts, e.g. N = 100); residual on jpf_sa + stall features (s0); pure SAC with a broader mix
  (s0); blend on jpf seed 2 (CIs). Training mix: harsh removed, f_obsnoise + f_net added. Launched 02:49,
  wall cap ≈ 05:25. Low-priority agent investigates the harsh env anomaly.
- 03:35 — bug fixed — **Harsh anomaly explained** (`chase/envs/NOTES_harsh_anomaly.md`): `ChaseEnv` clipped every
  command to a *fixed* box sized for the nominal 1520 px pane; harsh/ood randomise the pane (1200–1900 px), so the blue
  stuck at x = 1492 while the green moved past it (all 3575 flagged oracle ticks had their target beyond the box).
  The same fixed box was in the **live SAC client** — on a real screen wider than 1520 px it would have pinned the
  blue. Fix: the right/bottom limit grows with the furthest green seen (the classical controllers' rule), in env
  and live. Oracle on the repro cell 6.22 % → 0.01 %; env:lead 1.14 % vs client-route 1.00 %, i.e. the "≈ 2 pp
  env-route pessimism under harsh" reported earlier (guard study, wf4c, wave 1) *was this bug*. Consequences: all
  earlier harsh env-route rows (SAC, env:jpf, oracle) are invalid; wave-1 SACs saw harsh in 5 % of training with the
  bug; wave 2 excludes harsh (unaffected, and its running processes keep the old code, which only matters on
  randomised panes). P5 eval runs with the fixed code.
- 05:42 — P4 done — **Wave 2** (`results/autoresearch/wave2.md`, same paths as wave 1). Average Error % over the 6
  noise profiles (s_nominal, s_relaxed, s_heavy, s_extreme, f_rxslow, realistic):
  | method | (200,50) | (300,25) | (100,10) |
  |---|---|---|---|
  | lead | 2.96 | 2.39 | 11.34 |
  | jpf | 2.47 | 2.07 | 11.28 |
  | jpf_sa (classical, stall-aware) | **2.23** | 1.62 | 13.03 |
  | residual SAC on jpf (w1, 2 seeds) | 2.76 | 2.03 | 10.83 |
  | blend-gate SAC on jpf (3 seeds) | 2.58 | 1.99 | **10.02** |
  | blend-gate SAC on jpf_sa (2 seeds) | 2.55 | 1.98 | 10.76 |
  | residual SAC on jpf_sa (1 seed) | 2.63 | 1.77 | 11.84 |
  | pure SAC (w1 / w2) | 2.93 / 2.73 | **1.61** / 1.68 | 10.71 / 10.55 |
  Per profile: residual-on-jpf_sa is best of all under relaxed stalls at (200,50) 1.34 and (300,25) 1.02; pure SAC
  is best under extreme stalls everywhere (≈ 2.7 vs ≈ 5–5.5); every jpf-based method (classical or SAC) suffers under
  extreme stalls; pure SAC remains weak under `realistic` at (200,50) (7.0–8.1).
  *Verdict:* no single winner. SAC wins where the structured filter is weak (N = 100) or its assumptions break
  (extreme stalls); the stall-aware classical filter wins where its assumptions hold (N ≥ 200, moderate noise).
  *Decision:* with ~3 h left, **wave 3 = extra seeds** (blend on jpf_sa s2, residual on jpf_sa s1/s2, pure s1, blend on
  jpf s3) so every main SAC variant has ≥ 3 seeds (≥ 2 for pure); auto-eval after training (≈ 08:20 → 08:50). Final
  docs written in parallel.
- 05:44 — docs + deploy — COMPARATIVE_STUDY §4/§6/§7 and MORNING_BRIEF.md written. Agent launched to add live/export support for blend-gate and jpf/jpf_sa-based SAC bundles (the gap flagged in the brief). Wave 3 training until ≈ 08:10, auto-eval after.
- 06:11 — deploy done — live/export for all SAC variants (0 differing commands vs env); bugs fixed: live jpf base with untuned knobs; blend clip box. Bundles in deploy/.
- 08:35 — P5 done — **Wave 3** evaluated (`results/autoresearch/wave3.md`). With 3–4 seeds per SAC variant the
  wave-2 conclusions hold (differences that matter are several seed-sds wide): residual SAC on jpf_sa best under
  relaxed stalls (200,50) 1.33 ± 0.08 and (300,25) 1.05 ± 0.04; pure SAC best under heavy/extreme stalls (1.82 / 2.78 at
  (200,50)); blend-gate SAC on jpf best at (100,10) (10.18 ± 0.48 avg vs jpf 11.28); jpf_sa best on average at N ≥ 200.
  COMPARATIVE_STUDY §6–7 and MORNING_BRIEF finalised. Scheduler cancelled. End of the overnight run.
