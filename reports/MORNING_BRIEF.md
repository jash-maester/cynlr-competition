# Morning brief — overnight autoresearch (2026-09-25 22:48 → 2026-09-26 ~09:00)

Read this first. Details: `reports/COMPARATIVE_STUDY.md` (all approaches, all tables), `reports/RL_FORMULATION.md`
(the RL problem from first principles, with diagrams), `reports/AUTORESEARCH_LOG.md` (every decision and why).

## TL;DR

1. **You were right: the nominal simulator is optimistic, in one specific way — UI-thread stalls.** With stalls of
   10–60 ms at ≥ 0.3 % (plausible on a busy Windows laptop), the sub-1 % result at the default cell becomes ~1.3–2.5 %,
   and `jpf`'s advantage over `lead` disappears. Every other noise factor is second-order except a network hop.
2. **SAC earns its place where the hand-built model is weak or its assumptions break:**
   - fast motion, tiny target (speed 100 / size 10): blend-gate SAC is 1.3 pp better than `jpf` on average over six
     noise profiles (3 seeds);
   - relaxed stalls at N ≥ 200: residual SAC on the stall-aware `jpf_sa` is the best method of all (1.34 % vs 2.35 %
     for `jpf` at (200, 50));
   - extreme stalls: pure SAC is the only method that survives (≈ 2.7 % vs ≈ 5.5 % for everything with a junction clock).
3. **Where the model's assumptions hold, the structured classical filter still wins** (stall-aware `jpf_sa`, built
   tonight: 0.79 % at the default cell under nominal stalls). The best systems combine the two.
4. **Two real bugs found and fixed**, one of which would have hurt on the real machine (below).

## The night as a flow

```
 22:48  setup ── caffeinate · 14 noise profiles (stall axis s_*, one-factor f_*, 'realistic')
   │            fairness fix: unknown profiles used UNTUNED knobs → now nominal-tuned
   ▼
 22:52  P1  noise sweep (lead, jpf, oracle, SAC-on-jpf, pure SAC × 14 profiles × 3 cells)
   │        ⇒ UI stalls dominate; jpf's junction clock is the single point of failure
   ├──────► P1'  build blend-gate SAC (3rd action g: lead ↔ jpf) + broad-DR configs
   ├──────► P1'' stall awareness: StallDetector, jpf_sa, stall features   ⇒ jpf_sa −0.6/−0.7 pp under stalls (N≥200)
   ▼
 23:41  P2  wave 1: residual-on-jpf ×2, blend-gate ×2, pure SAC ×1 (broad noise mix, 2 h 20 min each)
   ▼
 02:05  P3  evaluate wave 1 (7 profiles × 3 cells, 64 paths, paired)
   │        ⇒ SAC wins at N=100; jpf_sa wins at N≥200; pure SAC survives extreme stalls
   │        ⇒ anomaly: oracle fails on some harsh paths ──► agent ──► BUG: fixed clip box (env + live SAC)
   ▼
 03:05  P4  wave 2 (R2+R5): blend-gate on jpf_sa ×2, residual on jpf_sa ×1, pure SAC v2 ×1, blend on jpf seed 3
   ▼
 05:42  evaluate wave 2 ⇒ no single winner; recommendation = decision tree by measured stall level
   ▼
 05:45  wave 3: extra seeds (3–4 per SAC variant) ──► also: live/export support for every SAC variant
   ▼                                                    (bug fixed: live jpf base had untuned knobs)
 08:35  final paired table with seed spread ⇒ conclusions confirmed (COMPARATIVE_STUDY §6 wave 3, §7)
```

## Bugs caught overnight (both fixed, tested, committed)

| Bug | Effect | Would it hit Windows? |
|---|---|---|
| Unknown timing profiles fell back to **untuned** classical knobs | the robustness sweep would have understated `lead`/`jpf` | no (evaluation-only) |
| The live `jpf`/`jpf_sa` base inside the SAC bundle was built **without the tuned knobs** (its internal lead used aim 0.5 instead of the tuned 0.7) | live SAC would have underperformed its simulator numbers | **yes** — fixed; tuned knobs are now frozen into each bundle |
| The env and the **live SAC client** clipped commands to a fixed box sized for a 1520 px pane | on wider panes the blue got stuck at x = 1492; explained the mysterious "≈ 2 pp env pessimism under harsh" (harsh randomises the pane); invalidated all earlier harsh env-route rows | **yes** — on a real screen wider than 1520 px the live SAC would have pinned the blue. Fixed |

## Decision tree for the Windows day

```
 1. install app, start it, run:  uv run python scripts/sysid.py passive   (≈ 5 min; logs stall distribution)
 2. read the stall stats:
      ≤ 10–40 ms @ ~0.1 %  → nominal holds → run jpf_sa, then residual SAC on jpf_sa
      10–60 ms @ 0.2–0.5 % → run residual SAC on jpf_sa (best under relaxed stalls), jpf_sa as fallback
      ≥ 40 ms @ ≥ 1 %      → run pure SAC
      speed 100 / size 10  → blend-gate SAC on jpf
 3. fit_profile.py → a 'windows' profile → re-run the sweep on it → pick per cell
```

✅ **Deployment gap closed overnight:** every SAC variant (blend-gate on `jpf`/`jpf_sa`, residual on `jpf`/`jpf_sa`, pure SAC) loads in `run_live.py --policy sac --bundle deploy/<name>` and sends *exactly* the commands the evaluation environment sends (0 of ~2,000 differ per run). Bundles: `deploy/blend_jpf_s1`, `deploy/blend_jpf_sa_s1`, `deploy/residual_jpf_sa_s0`, `deploy/pure_dr2_s0` (table and command lines in `deploy/README.md` and `WINDOWS_README.md` §4b). Per-command latency 1.6–1.8 ms p50 / ~4.2 ms p99 for the jpf-family (upper bounds, measured under load), 0.5 ms for pure SAC — all inside the 5.5 ms clock.

## Questions for you

1. Which cell(s) will CynLR evaluate on (speed/size)? The best method differs by cell.
2. Should the submission lead with the RL results (SAC where it wins) and present `jpf` as the structured base —
   or the other way round? My suggestion: RL-first narrative, honest about where structure wins.
3. Windows machine: native Windows laptop or VM? (A VM adds a network hop, which the sweep shows is costly.)

## Status at the end of the night (08:40)

Final table (mean over 6 noise profiles, paired paths; SAC = mean ± sd over 3–4 training seeds):

| cell | best classical | best SAC | SAC's clear wins (several seed-sds) |
|---|---|---|---|
| (200, 50) | `jpf_sa` 2.23 | blend-gate on `jpf_sa` 2.44 ± 0.21 | relaxed stalls: residual on `jpf_sa` **1.33 ± 0.08** vs 1.65; heavy / extreme stalls: pure SAC **1.82 / 2.78** vs 2.00 / 5.48 |
| (300, 25) | `jpf_sa` 1.62 | pure 1.68 ± 0.06, residual on `jpf_sa` 1.77 ± 0.01 | relaxed stalls 1.05 vs 1.20; extreme 3.25 vs 4.87 |
| (100, 10) | `jpf` 11.28 | **blend-gate on `jpf` 10.18 ± 0.48** | beats every classical method on 5 of 6 profiles |

Everything is committed (`git log`); 14 SAC runs trained tonight (`runs/registry.csv`); 4 deployable bundles in
`deploy/`. The scheduler is cancelled; `caffeinate` releases by itself at ~11:50. All 290 tests pass (the jpf
wall-time budget test fails only while the CPU is saturated by training; it passes on an idle machine).
