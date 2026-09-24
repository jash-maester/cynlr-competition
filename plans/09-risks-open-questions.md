# 09 — Risks, Open Questions, Decisions

## Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Some constants can't be linked to their nodes in P0 | Simulator inexact | Turn them into randomisation ranges; resolve in P6 measurements |
| Real Windows timing differs a lot (UI-thread property nodes are slow) | Sim-to-real gap | Wide timing randomisation (`harsh`, spikes); online fine-tuning in P6 |
| The classical baseline already reaches ~0 % errors | SAC gains look marginal | Fine: report it honestly. Focus the SAC story on robustness (`harsh`, `ood`) and junctions |
| Pure SAC struggles to learn to lead from scratch | Weak A1 | Expected; it motivates A2. Curriculum + relative observations help |
| B-spline numerics differ from NI's analysis library | Tiny path mismatch | Sub-pixel; irrelevant after integer rounding. Verify with aaa/bbb |
| `Position` = top-left corner and the two dots have different sizes | Systematic offset | Resolve in P0; the env handles it in the observation/action transform |
| Python GC / jitter in the live client | Delay spikes | gc.disable during the run, preallocated buffers, TorchScript actor |

## Open questions (answered by P0 or P6)
1. The L2 green tick period and the L4 send period.
2. Ball_Bounds(size) and whether Error X/Y uses a strict or non-strict comparison.
3. Path junction: is P₀' = the previous end? Is the velocity continuous?
4. How Speed maps to N, and whether the path is resampled uniformly in parameter or in arc length.
5. When Err_cnt resets, and whether it counts only while a client is connected.
6. Does L3 apply every queued command or only the latest?
7. Exact bounds test: Position-vs-Position, centre-vs-centre, or rect-inside-rect? Strict or ≤?
8. Are the seeds generated in polar form (angle/radius from the previous point)? What are `upper/lower limit`?
9. Does L4 send faster than L2 moves (multiple scoring samples per green position)?

## Decisions for you
1. **Python 3.12 via uv**. OK? (Alternative: 3.14 system, with a risk on torch wheels.)
2. **`git init` in `/Users/jash/Work/CynLR`**. OK? Private remote later?
3. **Scope of A3:** layers 1–3 by default; DCAC correction (4) and GRU (5) only if `harsh` shows a gap. OK?
4. **Compute:** fine to run multi-hour SAC trainings in the background on this MacBook?
5. **Workflows:** WF-1 … WF-5 as in 07. Start with WF-1 (RE → SPEC) and check in with you after it?
