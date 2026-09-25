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
