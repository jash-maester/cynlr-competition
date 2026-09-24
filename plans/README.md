# Chase the Dot — Build Plan (review before build)

CynLR "RL Problem Statement": steer a **blue dot** over TCP so that it follows a **green dot**
moving along random paths. Target: **Error % < 1 %** on random paths in Testing Mode.

We only have a Windows build. So the plan is to **reverse-engineer the app, replicate it on macOS as a
simulator, reach the best results there, and then confirm them on real Windows hardware.**

## Decisions locked in

| Decision | Choice |
|---|---|
| RL algorithm | **SAC only**, hand-written in pure PyTorch (no SB3 / RL libraries) |
| Env API | Gymnasium-compatible interface, but the simulator core is our own vectorised NumPy |
| Classical tier | Kalman / α-β-γ filters with a d-step forecast and online delay estimation (Smith-predictor style) |
| Learned tier | (a) pure SAC, (b) **residual SAC** on top of the classical predictor, (c) **delay-aware SAC** |
| Robustness | Domain randomisation: delay, jitter, loop-phase offsets, packet drop/duplicate, noise, latency spikes |
| Platform | macOS (Apple Silicon) now; Windows later for validation and final runs |
| Ground truth | App logic recovered from the binary, cross-checked on the real app once Windows is available |

## Documents

| # | File | What it covers |
|---|---|---|
| 00 | [00-reverse-engineering.md](00-reverse-engineering.md) | What we recovered from the binary, how, and what's still open |
| 01 | [01-problem-formulation.md](01-problem-formulation.md) | POMDP: state, observation, action, transition, reward, episodes |
| 02 | [02-simulator.md](02-simulator.md) | Digital twin of the app's loops, timing model, domain randomisation, TCP stub server |
| 03 | [03-classical-baselines.md](03-classical-baselines.md) | Echo → polynomial → α-β-γ → Kalman (CA / constant-jerk / IMM) → Smith predictor + delay estimation |
| 04 | [04-sac.md](04-sac.md) | Pure-PyTorch SAC design, hyperparameters, sanity checks |
| 05 | [05-residual-and-delay-aware.md](05-residual-and-delay-aware.md) | Residual SAC and delay-aware SAC architectures |
| 06 | [06-evaluation.md](06-evaluation.md) | Metrics, test grid, seeds, comparisons, reporting |
| 07 | [07-repo-and-milestones.md](07-repo-and-milestones.md) | Code layout, milestones, acceptance criteria, build orchestration |
| 08 | [08-windows-bringup.md](08-windows-bringup.md) | What to do when you have the Windows machine: identifying the system's real parameters, confirming the twin, final runs |
| 09 | [09-risks-open-questions.md](09-risks-open-questions.md) | Risks, unknowns, decisions needed from you |
| 10 | [10-critical-review.md](10-critical-review.md) | **Researcher review**: new binary facts, formulation weaknesses, reprioritised plan |
| — | [KICKOFF.md](KICKOFF.md) | **Build orchestration**: phases, workflows, agents, gates, conventions, status |

## The whole pipeline at a glance

```
 ┌──────────────┐   ┌──────────────┐   ┌───────────────┐   ┌───────────────┐   ┌──────────────┐
 │ P0 Reverse-  │──►│ P1 Simulator │──►│ P2 Classical  │──►│ P3 SAC (pure) │──►│ P4 Residual  │
 │ engineer     │   │ twin + Gym   │   │ Kalman/αβγ +  │   │ PyTorch core  │   │ SAC + Delay- │
 │ exact spec   │   │ env + TCP    │   │ Smith + delay │   │ + sanity      │   │ aware SAC    │
 └──────────────┘   │ stub server  │   │ estimator     │   └───────────────┘   └──────┬───────┘
                    └──────────────┘   └───────────────┘                              │
                                                                                      ▼
 ┌──────────────────────────────── Windows (later) ──────────────┐   ┌───────────────────────────┐
 │ P6 Measure real app → confirm twin → fine-tune → final eval   │◄──│ P5 Evaluation grid,        │
 └───────────────────────────────────────────────────────────────┘   │ ablations, report          │
                                                                     └───────────────────────────┘
```

## What I need from you

See [09-risks-open-questions.md § Decisions for you](09-risks-open-questions.md#decisions-for-you).
