# Overnight autoresearch plan (2026-09-25 22:50 → ~2026-09-26 09:00)

Owner: orchestrator (Claude). Jash is asleep; decisions follow the rules below and are logged in
`reports/AUTORESEARCH_LOG.md` (hypothesis → experiment → result → decision). Everything runs on this MacBook
(`caffeinate` holds idle sleep off until ~11:50).

## Questions for the night

1. **Sim-to-real risk:** is the twin too optimistic? How do `lead`, `jpf` and the SAC policies degrade as each noise
   factor moves from *tighter* to *more relaxed* than nominal (UI stalls 10–20 → 10–60 → 40–100 ms at 0.1–1 %, clock
   jitter, slow RX loop, slow UI tick, packet loss, observation noise, network hop, client spikes)?
2. **RL-first:** can SAC (continuous actions) become the best *and* most robust controller, if it is trained under
   broad domain randomisation, and given a way to decide when to trust the structured `jpf` hedge?
3. **Comparative study:** which approach wins where, and why?

## Phases

| Phase | What | Budget | Output |
|---|---|---|---|
| P1 | Noise-sensitivity sweep of existing methods: `lead`, `jpf`, oracle, SAC-on-jpf (s0), pure SAC; 14 profiles (`s_*` stall axis, `f_*` one-factor, `realistic`) × 3 cells × 64 paths; all classical knobs = nominal-tuned | ~1 h | `results/autoresearch/sweep1.md` |
| P1' | (parallel) build wave-1 SAC variants: residual-on-jpf with broad DR, **blend-gate SAC** (a 3rd action g ∈ [0,1] blends lead ↔ jpf, plus residual; zero-init = jpf), pure SAC with broad DR | ~1 h | configs + tests |
| P2 | Wave 1 training: residual_dr s0/s1, blend s0/s1, pure_dr s0 (5 runs, 2 h 20 min wall cap). **Launch only after sweep1 has finished** (CPU contention would eat the fixed wall budget). Commands: `chase/rl/NOTES_blend.md` | ~2.5 h | `runs/…` |
| P1'' | (parallel, low priority) stall awareness: `StallDetector`, `lead_sa` / `jpf_sa`, stall features for SAC; eval on stall profiles → `results/autoresearch/stall_aware.md`. Feeds wave 2 (better base and/or stall features) | ~1.5 h | code + results |
| P3 | Evaluate wave 1 on the key robustness profiles (s_nominal, s_relaxed, s_heavy, s_extreme, f_rxslow, realistic, harsh) × 3 cells | ~1–1.5 h | `results/autoresearch/wave1.md` |
| P4 | Wave 2: follow the decision rules below | ~2.5 h | `runs/…` |
| P5 | Final evaluation + documents: `RL_FORMULATION.md`, `COMPARATIVE_STUDY.md`, log, report update | ~1.5 h | `reports/` |

## Decision rules (applied after P3)

- **R1 — robust winner:** a SAC variant whose mean Error % is ≤ `jpf` on ≥ 5 of the 7 key profiles on the default
  cell (200, 50) *and* never more than 0.5 pp worse elsewhere → wave 2 = 3 more seeds of it (confidence intervals for
  the report) + one variant with a larger correction range.
- **R2 — SAC wins nominal only:** better than `jpf` in s_nominal/s_tight but worse under heavy stalls → wave 2 =
  same variant with the stall-heavy profiles up-weighted (curriculum ending at 50 % stall-heavy) + a larger gate
  entropy target (the gate must not collapse early).
- **R3 — SAC loses everywhere:** diagnose from logs (|a|, g, α, critic loss); wave 2 = the residual scale halved +
  longer critic warm-start; keep `jpf` as the deployable default and say so.
- **R4 — the sweep shows `jpf` itself collapses** under a *plausible* profile (s_relaxed, realistic, f_rxslow) while
  `lead` does not → prioritise the blend-gate SAC (it can fall back to lead) and flag the sim-to-real risk loudly.
- **R5 — stall awareness helps:** if `jpf_sa` beats `jpf` under s_relaxed/s_heavy without losing in s_nominal, wave 2 uses `jpf_sa` as the base and adds the stall features (whichever SAC variant wins wave 1).
- Always: the headline number is paired against `jpf` on the same paths; single seeds are labelled as such.

## Guardrails

- Never overwrite earlier results; every result file is tagged by phase.
- If a run crashes, relaunch once; if it crashes twice, log it and move on.
- If rate-limited, the scheduler resumes at the next tick; nothing depends on the session staying alive except
  launching the next phase.
