# 07 — Repo Layout, Milestones, Build Orchestration

## Environment
- `uv`-managed project, **Python 3.12** (safest for PyTorch wheels; the system Python is 3.14).
- Dependencies: `torch`, `numpy`, `scipy` (splines, stats), `gymnasium`, `matplotlib`, `tensorboard`, `pyyaml`,
  `pytest`. RE only: `pillow` + vendored `pylabview`.
- `git init`, with `.gitignore` covering: `Chasing_the_Dot_pkg*`, `re/extracted/`, `runs/`, `*.pt`.

## Layout

```
CynLR/
  plans/                    ← these docs
  re/
    tools/                  extract.py (zip→nipkg→exe→LVzp→VIs→XML), bdgraph.py, outline.py, constmap.py
    SPEC.md                 recovered behavioural spec (the simulator's source of truth)
    extracted/              (gitignored) VIs, XML
  chase/
    protocol.py             20/17/13 B codec, framing, CRLF validation
    sim/                    path.py, bounds.py, timing.py, core.py (VecTwin), server.py (TCP stub)
    envs/                   chase_env.py, obs.py, reward.py, delay_est.py, backends/{sim,tcp}.py
    classical/              fd.py, poly.py, abg.py, kalman.py (CA/CJ), imm.py, spline_fit.py, smith.py
    rl/                     networks.py, replay.py, sac.py, normalizer.py, trainer.py, residual.py, delay_aware.py
    eval/                   harness.py, metrics.py, plots.py
  configs/                  sim_profiles.yaml, sac_*.yaml, eval_grid.yaml
  scripts/                  re_extract.py, train.py, evaluate.py, run_live.py (TCP client), sysid.py
  tests/                    protocol, sim determinism, bounds, delay estimator, SAC sanity
  reports/                  results.md, figures
```

## Milestones and acceptance criteria

| # | Milestone | Acceptance |
|---|---|---|
| **P0** | RE → `re/SPEC.md` | Every ❓ in 00 is resolved or explicitly turned into a randomisation range; aaa/bbb render plausibly |
| **P1** | Simulator + env + stub server | SPEC tests pass; simulator runs well over 10⁵ steps/s (B = 32); TCP stub ↔ client round-trip test; `ideal` profile deterministic under a seed |
| **P2** | Classical tier + delay estimator | d̂ within ±0.1 tick of the true value in `nominal`; tuned S+best filter evaluated on the full grid |
| **P3** | Pure SAC | Pendulum and toy-lead sanity checks pass; A1 beats B0 and B1 on the headline cell |
| **P4** | Residual + delay-aware SAC | A2 ≥ the best classical everywhere and strictly better on the headline cell; A3 ablations done |
| **P5** | Eval + report | `reports/results.md` with the full grid, confidence intervals, junction analysis |
| **P6** | Windows (later) | See 08 |

## Build orchestration (the "workflows")

The build runs as orchestrated multi-agent workflows, one per phase group, each with a verify/review
stage before its outputs are accepted:

```
 WF-1  P0 RE ───────────────────────────► re/SPEC.md   (sequential; I drive it, agents verify claims)
 WF-2  P1 build  ┬─ agent: protocol + stub server + tests
                 ├─ agent: sim core (path/bounds/timing/VecTwin) + tests
                 └─ agent: env + obs/reward/delay-est          → integration + review agent
 WF-3  P2 ∥ P3   ┬─ agent: classical tier + tuning
                 └─ agent: pure-PyTorch SAC + sanity checks    → review agent
 WF-4  P4        ┬─ agent: residual SAC
                 └─ agent: delay-aware SAC layers              → training runs (background)
 WF-5  P5        eval grid + report + adversarial review of the claims
```
Long training runs go in the background; results feed the report. Each workflow ends with a check-in with you.

## Rough compute budget (MacBook, CPU)
- Classical tuning: minutes.
- SAC: ~1–3 M env steps per agent × 3 seeds; estimate 1–3 h per run at UTD 1 with B = 32. Residual converges faster.
