# KICKOFF — Build Orchestration for "Chase the Dot"

This file is the single entry point for building the project. A fresh session should be able to read this file,
the plan docs it references, and continue from the **Status** table at the bottom.

## 0. Ground rules (apply to every phase)

| Rule | Detail |
|---|---|
| Source of truth | `re/SPEC.md` for app behaviour; `plans/*.md` for design; `configs/*.yaml` for numbers. Code never hard-codes a SPEC number: it reads a config |
| Confidence tags | Every SPEC statement carries ✅ / 🟡 / ❓. Anything ❓ becomes a randomisation range in the simulator and an entry in the Windows sysid list |
| Purity | RL = pure PyTorch + NumPy. No SB3 / CleanRL / rllib / gymnasium-robotics. `gymnasium` only for the `Env` API types and Pendulum sanity |
| Tests before merge | Each agent task ends with `pytest` green for its area and a short `NOTES.md` explaining any deviation from the plan |
| Never share the binary | `Chasing_the_Dot_pkg*`, `re/extracted/`, `*.exe`, `*.vi` are gitignored. Nothing extracted is ever pasted into reports |
| Real-time hygiene | Live client: `TCP_NODELAY`, single `send()` per 13-byte frame, event-driven `recv`, act on newest packet, one `P` per new green, reconnect on desync |
| Metric | **Error % = flagged UI ticks / ticks since path start** (app scores once per 5 ms green tick, resets per path — re/SPEC.md §3). The packet flags are samples of that signal. Report pass rate (< 1 %), mean, p95. Never report the return |
| Determinism | Every sim run is reproducible from `(config hash, seed)`. Eval seeds ≥ 100000 are never used in training |
| Check-ins | Each workflow ends with a check-in with Jash: what was built, what changed vs. the plan, what's next. No phase starts without the previous gate passed |

## 1. Environment bootstrap (WF-0, ~15 min)

```
uv init --python 3.12 ; uv add torch numpy scipy gymnasium matplotlib tensorboard pyyaml pytest pyarrow
git init ; .gitignore (see rule "Never share") ; pre-commit: ruff + pytest -q
mkdir -p re/tools re/extracted chase/{sim,envs,classical,rl,eval} configs scripts tests reports runs
```
Gate: `uv run pytest` runs (0 tests OK); `uv run python -c "import torch; print(torch.__version__)"` works;
`git log` shows the initial commit with plans/.

## 2. Workflows

Each workflow = a set of agent tasks with explicit inputs / outputs / acceptance, followed by a **review agent**
that adversarially checks the outputs against the plan docs, then a check-in.

### WF-1 — Reverse engineering → `re/SPEC.md`  (P0)
Sequential; I drive it, agents verify.

| Task | Input | Output | Acceptance |
|---|---|---|---|
| RE-1 Extraction pipeline | zip | `re/tools/extract.py`: zip → nipkg → exe → LVzp → VIs → XML (idempotent) | Reruns from scratch in < 2 min |
| RE-2 Primitive table | BDHb XML | `re/tools/prims.py`: primIndex → function name (from labelled nodes, terminal counts, icons) | ≥ 90 % of primitives in L2/L3/L4 named |
| RE-3 Constant values | DFDS/DSIM/TM80 | `re/tools/constmap.py`: heap TypeID → value | Timer, waits, degree, ntimes, bytes-to-read, limits resolved or marked ❓ |
| RE-4 Loop traces | graph | `re/traces/L2.md, L3.md, L4.md` pseudocode with node refs | Each output (green pos, blue pos, Error X/Y, Err_cnt) traced to its inputs |
| RE-5 SPEC | traces | `re/SPEC.md` with confidence tags + `configs/spec.yaml` | Every item of `plans/00` §"What the simulator needs" has a status; aaa/bbb render plausibly |
| RE-R Review | SPEC | `re/REVIEW.md` | Independent agent re-derives 5 random SPEC claims from the XML |

**Must resolve (10-critical-review A1/A2/A4):** bounds test + Position convention; scoring clock (L4 vs L2); seed generation
(polar? limits?); L2/L3/L4 timing constants. Gate: check-in with Jash on SPEC.

### WF-2 — Simulator, env, stub server  (P1)
Parallel agents, then integration.

| Task | Output | Acceptance |
|---|---|---|
| SIM-1 Protocol | `chase/protocol.py` + tests | Encodes/decodes all three frames; rejects bad CRLF; property-based round-trip test |
| SIM-2 Path generator | `chase/sim/path.py` | Matches SPEC; renders aaa/bbb; unit test on spline properties (endpoint interpolation, N samples) |
| SIM-3 Bounds + scoring | `chase/sim/bounds.py` | Exact SPEC §3 test (Pb* = Pg + Sg − 20, ±2T); Error % on the UI-tick clock, reset per path |
| SIM-4 Timing model | `chase/sim/timing.py` | Event-time L2/L3/L4 clocks; profiles `ideal/nominal/vm/harsh/ood` in `configs/sim_profiles.yaml`; delay distribution test |
| SIM-5 VecTwin + Env | `chase/sim/core.py`, `chase/envs/*` | `ChaseEnv(backend="sim")` Gymnasium-compatible, batched; > 1e5 steps/s at B=32; deterministic under seed |
| SIM-6 Stub server + TCP backend | `chase/sim/server.py`, `chase/envs/backends/tcp.py` | Real client ↔ stub round-trip test; partial-frame test (server stalls like the app); reconnect test |
| SIM-7 Replay backend + log format | `chase/envs/backends/replay.py`, parquet schema | A logged session replays deterministically |
| SIM-R Review | | Fidelity checklist from `plans/02` ticked; ❓ items are ranges, not constants |

Gate: `scripts/run_live.py --backend stub` runs a random policy end-to-end; check-in.

### WF-3 — Classical tier + MVS ∥ SAC core  (P2 ∥ P3)

| Task | Output | Acceptance |
|---|---|---|
| CL-1 Delay estimator | `chase/envs/delay_est.py` | d̂ within ±0.1 tick of truth in `nominal`; dither logic; handles identical commands |
| CL-2 Predictors B0–B5 | `chase/classical/*` | Each passes a synthetic-path unit test; tuned per profile via `scripts/tune_classical.py` |
| CL-3 **B6 spline-aware fit** | `chase/classical/spline_fit.py` | Recovers the path after k+2 samples in `ideal`; graceful degradation with noise |
| CL-4 **Bayes hedge at junctions** | `chase/classical/hedge.py` | Monte-Carlo over the seed prior; maximises P(in box); beats "aim at the mean" at junctions |
| CL-5 Smith wrapper + known-path mode | `chase/classical/smith.py`, `known_path.py` | Fractional-horizon forecast; tolerance-aware target choice; aaa/bbb playback |
| CL-6 Oracle + error budget | `chase/eval/oracle.py`, `error_budget.py` | Oracle Error % per cell; decomposition forecast / delay / rounding / clock-skew |
| **MVS gate** | `scripts/run_live.py --policy classical` | Runs against the stub server for 10 min without desync; packaged with a Windows README |
| RL-1 Networks + replay | `chase/rl/networks.py`, `replay.py` | Tanh-Gaussian log-prob test vs. numerical; replay wraparound test |
| RL-2 SAC | `chase/rl/sac.py`, `trainer.py` | Pendulum ≥ −200 by 20k steps; 1-D toy-lead env learns a = +v |
| RL-3 Action heads | pure `(Δx,Δy)` in velocity units; `(Δx,Δy,gate)` variant | Both run on Chase `ideal`; pure SAC beats B0 and B1 on the headline cell |
| RL-R Review | | Hyperparameters in `configs/sac_*.yaml`; inference < 0.3 ms single-sample CPU; TorchScript export test |

Gate: results table for classical + oracle on the full grid (`reports/classical.md`); check-in.

### WF-4 — Residual SAC + delay-aware SAC  (P4)

| Task | Output | Acceptance |
|---|---|---|
| RS-1 Residual SAC | `chase/rl/residual.py` | Step-0 Error % == classical base (zero-init); ≥ base everywhere after training; strictly better on the headline cell or on `harsh` |
| DA-1 Augmentation + credit alignment | `chase/rl/delay_aware.py` | Aligned vs. n-step ablation; both paths tested |
| DA-2 Aux forecast head | same | Ablation shows effect on `harsh`/`ood` |
| DA-3 (stretch) DCAC-style resampling / GRU encoder | | Only if DA-1/2 leave a gap under `harsh` |
| TR-1 Training runs | `runs/registry.csv`, checkpoints | 3 seeds × {A1, A2, A3} + ablations; background; TensorBoard |
| WF-4-R Review | | Claims checked against registry; no eval-seed leakage |

Gate: `reports/rl.md`; check-in.

### WF-5 — Evaluation + report  (P5)

| Task | Output |
|---|---|
| EV-1 Grid harness | `scripts/evaluate.py`: all methods × grid, common random numbers, bootstrap CIs |
| EV-2 Figures | overlays, error-vs-time with flags, d̂ traces, N×size heatmaps, junction analysis, error budget |
| EV-3 Report | `reports/results.md` + narrative README (analysis → RE → twin → classical → RL → real) |
| EV-R Adversarial review | An agent tries to break every claim in the report |

Gate: check-in; freeze `v1-sim`.

### WF-6 — Windows bring-up  (P6, when hardware exists) — see `plans/08`
`scripts/sysid.py` → `scripts/fit_profile.py` → `windows` profile → rerun classical grid → live eval → optional
online fine-tune → `reports/sim2real.md`.

## 3. Agent task template (paste into each Agent prompt)

```
You are building <TASK-ID> of the CynLR Chase-the-Dot project.
Read first: plans/KICKOFF.md §0, plans/<relevant doc>.md, re/SPEC.md (if it exists), configs/.
Deliver: <files>. Tests: <files>. Update: <NOTES.md path>.
Constraints: pure PyTorch/NumPy; read numbers from configs; no network calls; no binary content in outputs.
Acceptance: <copy from the table>.
When done: run `uv run pytest tests/<area> -q`, summarise results + deviations in ≤ 15 lines.
```

## 4. Dependency graph

```
 WF-0 ─► WF-1 (RE→SPEC) ─► WF-2 (sim/env/stub) ─┬─► WF-3a classical + MVS ─┐
                                               └─► WF-3b SAC core ────────┴─► WF-4 ─► WF-5 ─► (WF-6 Windows)
 Independent of WF-1: RL-1, RL-2 (Pendulum/toy sanity) can start right after WF-0.
```

## 5. Status

| WF | State | Notes |
|---|---|---|
| WF-0 bootstrap | ✅ done 2026-09-24 | uv/py3.12/torch 2.14, git, layout, protocol codec |
| WF-1 RE → SPEC | ✅ done 2026-09-24 (`re/SPEC.md`, `re/REVIEW.md`) | awaiting Jash's sign-off → WF-2 |
| WF-2 sim | ✅ done 2026-09-24 (path, bounds, timing, VecTwin, stub server, TcpBackend, replay, ChaseEnv, aligned reward, oracle) | 121 tests; oracle 0 % at wide boxes; (500,10) floor ≈14 % with one cmd/packet → command clock needed (WF-3a) |
| WF-3 classical ∥ SAC | ✅ 2026-09-25 05:00 — SAC core; command clock; classical tier + grid (`reports/classical.md`) | best nominal: (100,10) 7.6 %, (200,50) 2.0 %, (300,25) 1.5 %, (500,100) 2.1 %, (500,10) ~85 %; misses are the post-junction transient → RL scope = active sensing with the fresh flags. MVS packaging (run_live --controller) pending |
| WF-4 residual / delay-aware | ◐ RS-1, DA-1/2, EV-1 done; 5 main runs finished 10:25 (residual 200/50: 1.89/1.76/2.06 %, base 2.24; 100/10: 7.99 %; pure 1.71 %); 6 ablation runs training | unified eval → reports/results/wf4.md next |
| WF-5 eval + report | ◐ 13:15: evaluate.py done; wf4 (nominal valid); fix (env in-flight guard + label collision) → wf4b running; REPORT.md draft running; active-sensing study running; SAC live packaging running | after fix + ablations: eval ablations → retrain best variant with guard + profile/cell randomisation |
| WF-6 Windows | ☐ blocked | no hardware yet (2026-09-24) |

Update this table at every check-in.

## Overnight plan (2026-09-24 night, authorised by Jash)
Proceed without check-ins: WF-3a (integrate ENV-2 / CL-A / CL-B → classical grid → `reports/classical.md`, MVS gate) →
WF-4 (residual SAC on the best classical base + delay-aware SAC; 3 seeds each, background training, registry) →
WF-5 draft (`scripts/evaluate.py`, `reports/results.md` draft). A cron tick every ~40 min resumes work if a rate limit or
stall interrupts it. Log every tick in `reports/overnight_log.md`. Morning check-in: results tables + what changed vs plan.
