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
