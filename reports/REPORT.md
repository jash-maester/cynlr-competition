# Chase the Dot: recovering the task, building a digital twin, and where RL helps

Technical report, CynLR "RL Problem Statement". Version of 2026-09-25 (evening). Every number can be traced to a file in this repository, named next to each table.

---

## 1. Summary

**The problem.** A Windows LabVIEW application moves a green dot along random smooth paths. A client connected over TCP receives 20-byte status packets and sends 13-byte position commands for a blue dot. The goal is to keep the blue dot "on" the green one with **Error % < 1 %** in Testing Mode (random paths).

**What was built** (macOS, no Windows machine available so far):

1. **A behavioural spec recovered from the shipped binary** (`re/SPEC.md`). Every statement carries a confidence tag, and an independent re-derivation of five key claims is in `re/REVIEW.md`. Several facts differ from the manual, and these facts decide the problem (§2).
2. **A continuous-time digital twin** of the app's three unsynchronised loops (`chase/sim`). It includes timing and noise profiles, a TCP stub server that speaks the exact protocol, a Gymnasium-style vectorised environment, and an oracle. It runs at 1.4·10⁵ packets/s (§4).
3. **A classical ladder**: echo, finite-difference lead, polynomial, α-β-γ, Kalman (CA and constant-jerk), IMM, a structure-exploiting spline fit, a Bayes junction hedge, and `jpf`, a junction particle filter over the recovered path-generation rule. All use online delay estimation, a Smith-style forecast horizon, and a client-side command clock with an in-flight guard (§6).
4. **SAC written from scratch in PyTorch**, plus residual SAC on the best classical base and delay-aware layers (§7). There is also a live client and a Windows bring-up kit (`WINDOWS_README.md`, `scripts/sysid.py`, `scripts/fit_profile.py`) (§8).

**Headline results** (twin, 5.5 ms command clock, 96 held-out paths per cell, common random numbers; mean Error % per path, with the share of paths below 1 % in brackets). Sources: `reports/results/wf4c.md` (nominal/harsh, all methods on the same paths), `wf4b.md` (per-cell residual and pure SAC), `jpf.md`, `classical.md`.

| cell (speed, size) | box ±2T | echo¹ | `lead` | **`jpf`** (classical, §6) | residual SAC on `lead`, per cell | pure SAC | residual SAC on `jpf`, 2 seeds | oracle |
|---|---|---|---|---|---|---|---|---|
| nominal (200, 50) | ±37.6 px | 39.1 | 1.74 (28 %) | **0.85–1.05** (57–66 %)² | 1.50 ± 0.06 (33 %) | 1.30 (36 %) | 1.11 / 0.96 (61 / 59 %) | 0.00 |
| nominal (300, 25) | ±24.4 px | 39.7 | 1.42 (30 %) | 0.70–0.86 (68–76 %)² | — | — | **0.63** / 0.76 (78 / 71 %) | 0.00 |
| nominal (100, 10) | ±45.6 px | 65.3 | 9.71 (3 %) | 8.14 (7 %) | 6.71 (5 %) | — | **6.37** / 7.25 (2 / 3 %) | 0.00 |
| nominal (500, 100) | ±8.0 px | 59.4 | 1.68 (14 %)³ | **1.34** (49 %)³ | — | — | — | 0.87⁴ |
| nominal (500, 10) | ±0.8 px | 99.9 | 90.5 | — | — | — | — | 4.88⁵ |
| harsh (200, 50) | ±37.6 px | — | 2.31 (22 %) | **2.19** (28 %) | — | — | 4.26 / 4.40⁶ | 2.07 |
| harsh (300, 25) | ±24.4 px | — | 2.14 (24 %) | **1.93** (27 %) | — | — | 5.42 / 7.22⁶ | 1.17 |
| harsh (100, 10) | ±45.6 px | — | **4.96** (7 %) | 6.34 (5 %) | — | — | 10.27 / 10.57⁶ | 4.87 |

¹ `reports/classical.md` (32 paths). ² The first number is `jpf` inside the training environment, the second through the deployable client's route (the two differ in how the in-flight guard counts commands; §8). ³ `reports/results/jpf.md` (a different set of 96 paths). ⁴ `jpf` given the true junction timing. ⁵ `chase/envs/NOTES_env.md` (32 paths). ⁶ Invalid: measured before the clip-box fix (§8); harsh environment-route rows are affected. See `reports/COMPARATIVE_STUDY.md` for the post-fix robustness sweep.


> **Overnight update (2026-09-26).** A robustness study (14 noise profiles) showed the nominal simulator is optimistic about UI-thread stalls; three SAC waves (14 runs, 3–4 seeds per variant) plus a stall-aware classical filter followed. Final paired results, the recommendation by measured stall level, and every approach's wins and losses are in `reports/COMPARATIVE_STUDY.md` (§5–§7); the RL formulation with diagrams is `reports/RL_FORMULATION.md`; the decision log is `reports/AUTORESEARCH_LOG.md`. Two bugs found overnight (fixed clip box in env and live SAC; untuned knobs in the live jpf base) invalidate the harsh environment-route rows marked below.

**Key insights**

- **The manual is not the task.** The packet's green position is 36–72 ms stale. Bytes 8–15 hold |green − blue|, not the blue position. Scoring happens on every 5 ms UI tick. The tolerance depends on *speed* as well as size: from ±45.6 px at speed 100 down to ±0.8 px at speed 500 / size 10. The scoring formula moves the perfect blue position to `Pb* = Pg + Sg − 20`. Getting these facts right mattered more than any choice of learner.
- **Misses happen after junctions, and most of that loss is avoidable.** When a new path starts, the client only sees it 36–72 ms later. For `lead`, 85–90 % of misses at the wide cells fall in the ~20 ticks after a junction. But the *rule* that generates new paths is known from the binary. A particle filter over that rule (`jpf`, §6) hedges across the plausible new paths and uses the fresh hit/miss flags; it halves the error and is the **first method below 1 % on average** (0.85–1.05 % at the default cell, 0.70 % at (300, 25)).
- **The flags carry real but bounded information.** Conditioning on the flags that our own commands produce cuts junction misses by a further 35–55 %. Deliberate probing to gain information adds almost nothing, because every informative flag is itself a miss (`reports/active_sensing.md`).
- **When to send matters as much as what to send.** One command per packet (6.5 ms) leaves UI ticks without a fresh command; a 5.5 ms client clock fixes that, but a clock faster than the app's receive loop builds a queue that ruins every later command. An in-flight guard is part of the controller, not an implementation detail (§8).
- **RL adds a refinement on top of the right structure, not a replacement for it.** Residual SAC improves its base in normal timing: on `lead` by 0.2–3 points on the cell it was trained on, and on `jpf` it gives the best results at (300, 25) and (100, 10). A better base gives a better RL result (SAC on `jpf` beats SAC on `lead` everywhere). Under harsh, stall-heavy timing the learned correction does *not* yet generalise: it is worse than its base, so the robust deployable choice today is `jpf`.

---

## 2. The problem as specified vs as it really is

The manual describes a TCP protocol and a scoring rule. Reading the application's own logic (method in §3) gave a different and more precise picture. The table lists the differences that change what a controller must do. Tags: **confirmed** = read directly from the wiring and constants; *inferred* = the structure is clear but one primitive or unit is unlabelled; **open** = unresolved, so the twin randomises it and it goes on the Windows measurement list.

| # | Manual / first reading | What the binary does | Tag | Consequence |
|---|---|---|---|---|
| 1 | Packet = green x, y, **blue x, y**, error flags | Bytes 8–15 are **\|gx − bx\|, \|by − gy\|** (absolute differences), not the blue position | confirmed structure, *inferred* abs | The client recovers blue only up to sign. The client auto-detects both readings (`chase/envs/backends/tcp.py`) |
| 2 | Packet green = current green | Green is a **snapshot** that refreshes at most every 30 ms (checked once per 6.5 ms TX iteration), and each packet carries the **previous** snapshot. So it is **36–72 ms old** (≈ 7–14 UI ticks). The error flags in the same packet are **fresh** | confirmed structure, *inferred* µs unit | Stale positions and fresh flags. The flags are the only low-latency information (§5) |
| 3 | Error counted per packet | Flags and counters are computed in the UI loop's **5 ms timeout case, once per green tick**. Error % = flagged ticks / ticks since the path start, and it **resets at every path end** | confirmed | The metric is per path. At speed 100 a path has 298 ticks, so < 1 % means **≤ 2 misses per path** |
| 4 | "Samples/s" slider = speed | Speed N = **samples per linear segment**. Each path is 3 segments (4 seeds, first seed = the previous end point), fitted with a least-squares cubic B-spline with centripetal parameters and 10 control points. A path has 3N − 1 points and lasts ≈ 3N − 2 ticks: **≈ 1.6 s at N = 100, ≈ 8.2 s at N = 500** | confirmed (count found by the review) | Speed changes both how fast the green moves and the tolerance (row 5). Position is continuous at junctions; velocity is not |
| 5 | Tolerance "by size" | Per axis: **T = (0.1·Size + 56·(1 − (Speed − 100)/400)) / 2.5**, and a tick is flagged when \|(Pg+Sg)/2 − (Pb+Sb)/2\| exceeds T | confirmed constants and algebra; `>` vs `≥` **open** | The box on the blue top-left is **±2T**; see the table below. Slow speeds give a *sub-pixel* box |
| 6 | Dots are compared by centre | The app compares `(Position + ButtonSize)/2`, not the true centre `Position + ButtonSize/2`. Green size Sg = 56·Size/100 px, blue Sb = 20 px (fixed) | confirmed (the review corrected Sb 24 → 20) | The perfect command is **`Pb* = Pg + Sg − 20`**: +36 px at size 100, −14 px at size 10. Aligning true centres would miss by (Sg − 20)/2, which fails every tick at (500, 10) |
| 7 | 'C' command changes speed | A 'C' updates the Speed slider value, so T changes at once. The speed event that regenerates the path is registered as a non-value-change (mouse) event, so **a TCP speed change probably does not change N** | *inferred* | Speed is set by whoever runs the GUI. The client **infers N** from junction spacing instead of assuming it. The twin randomises this |
| 8 | Read timeout 25 000 ms (label) | All RX read timeouts are **30 ms**. If no header arrives within 30 ms, the idle branch writes the blue Left/Top from the (empty) header bytes, probably a jump to (0,0) | confirmed wiring, effect **open** | The client must send at least every ~25 ms (we cap silence at 20 ms). A partial frame costs 30 ms, not 25 s |
| 9 | Commands are applied as they arrive | One command per RX iteration, with a ≥ 5 ms floor from an exit-notifier poll. Commands are read in CRLF mode (a `0D 0A` byte pair inside a payload desyncs the stream). There is no application-level queue: excess commands wait in the OS socket buffer | confirmed | Sending faster than ~5 ms builds a backlog. The client never sends coordinates whose bytes contain `0D 0A` (±1 px dither) |
| 10 | 700 × 500 plot | The play pane is ≈ 1506 × 1159 px (1489 × 1142 content area). Blue commands are clamped to the pane inset by 28 px | confirmed geometry, window-dependent | Near the left/top edge at small sizes the ideal blue position lies outside the clamp box and cannot be reached (this explains the oracle's 1.07 % in §4) |

**Tolerance on the blue top-left, ±2T (px)** (`chase/sim/bounds.py`; asserted in `tests/sim/test_bounds.py`):

| Speed \ Size | 10 | 25 | 50 | 100 |
|---|---|---|---|---|
| 100 (fastest) | **45.6** | 46.8 | 48.8 | 52.8 |
| 200 | 34.4 | 35.6 | **37.6** | 41.6 |
| 300 | 23.2 | **24.4** | 26.4 | 30.4 |
| 500 (slowest) | **0.8** | 2.0 | 4.0 | **8.0** |

Bold marks the evaluation cells. The table shows two regimes. At speed 100 the green moves ≈ 6 px per tick with a wide box, so the difficulty is *forecasting under delay*. At speed 500 it moves ≈ 1.2 px per tick with a box of under one pixel, so the difficulty is *exact integer reconstruction at the exact tick*. The evaluation grid covers both.

**Effective control delay.** Stale green (36–72 ms) + client compute (≈ 0.3 ms) + localhost network (≈ 0.1 ms) + RX apply (≤ 5 ms) comes to ≈ 45–85 ms, or **8–14 UI ticks**. The filters' mean forecast horizon is 66 ms (`reports/classical.md`, column H). At N = 100 that means aiming ≈ 85 px ahead of the last reported position.

---

## 3. Method: recovering a model of the app, then planning its validation

Only a Windows build was available, and there was no Windows machine. We chose a *sim-first* approach: recover the app's behaviour as precisely as possible, turn everything uncertain into a randomisation range, and plan a short measurement campaign to confirm or correct the model on the real app (§8). The client uses only the documented TCP interface. It does not automate the GUI, read process memory, or use the app's VI Server. The 'C' command is never an action: letting the agent widen the box would be reward hacking.

**How the behaviour was recovered** (tools in `re/tools/`; extracted material is gitignored and not reproduced here):

1. **Unpacking.** The installer is a package archive containing the LabVIEW runtime executable. Its embedded VI library is a lightly obfuscated ("LVzp") zip that the open-source `pylabview` parser unpacks (`re/tools/extract.py`, re-runnable from scratch).
2. **Block-diagram recovery.** The app was built with debugging enabled, so the block diagram was not stripped. `pylabview` converts it to a node/wire graph. `bdgraph.py`, `outline.py` and `looptrace.py` rebuild the wiring, list the structures inside each loop, and print per-loop dataflow traces.
3. **Primitive naming.** Most primitives carry only an index. They were named from labelled instances, terminal-type signatures, and three independent orientation anchors that fix the operand order of binary operations (`prims.py`).
4. **Constant mapping.** Each diagram constant's flattened value was decoded with its own type and cross-checked against the default-data section. **143 of 180 live scalar constants match one-to-one.** The remaining 37 are exactly the two classes LabVIEW does not store there (27 zero or empty values, 10 duplicates merged within a frame). This mapping resolved the timers, waits, read lengths and the tolerance constants (`constmap.py`, `re/traces/constants.md`).
5. **Loop traces.** Every output that matters (green position, blue position, flags, counters, packet bytes) was traced back to its inputs, loop by loop (`re/traces/L2.md`, `L3.md`, `L4.md`). Two early beliefs were wrong and were corrected here: the loop we had assumed was the path generator sits in a disabled diagram frame and is dead code, and the degrees-to-radians helper is never called.
6. **Independent review.** A separate agent re-derived five randomly chosen SPEC claims from the graph without seeing the original reasoning (`re/REVIEW.md`). Three were confirmed, one was confirmed with the exact green-size formula found, and one was **contradicted in part**: Speed counts samples per *segment*, not per path. The review also corrected the blue size (20 px, not 24) and the Error % denominator (the per-path tick counter, not the path length). These corrections changed the twin in ways that matter: the target offset, paths 3× longer, and the probable non-regeneration of the path on a TCP speed change.
7. **Plausibility checks.** The two seed files shipped with the app render as smooth curves with rounded corners that overshoot the pane origin, which matches the manual's "Paths Traced" figure (`reports/figures/paths_aaa.png`, `paths_bbb.png`, `paths_random.png`).

**Assumptions for the unknowns** (SPEC §8, mirrored in `configs/spec.yaml`). Each open or inferred item gets a nominal value from LabVIEW/Windows behaviour and a training range. Examples: UI tick 5.5 ms (range 5–9), packet period 6.5 ms (5.5–9), snapshot refresh 36 ms (30–40), RX floor 5 ms (5–8), strict comparison (both), idle jump on (on/off), TCP speed does not regenerate the path (both), one junction pause tick (1–3), pane 1520 × 1170 (W 1200–1900, H 800–1200). The internals of NI's B-spline fit (knot placement, endpoint handling) are a compiled library call. Plain least squares leaves the fitted curve 16.5 px (mean) from the first and last seeds, which would show as a small position jump at junctions. The twin randomises this, and a measurement on Windows is planned (`chase/sim/NOTES_path.md`).

---

## 4. Digital twin

```
                    continuous time (µs, int64), B environments in lock-step, NumPy-vectorised
 ┌──────────────────────────────────────────────── VecTwin (chase/sim/core.py) ───────────────────────────────────────┐
 │  UI loop  (tick ≈ 5.5 ms + jitter, stalls)          TX loop (≈ 6.5 ms)                RX loop (≥ 5 ms / command)   │
 │   ├ path.py: seeds → 3 ramps → LS B-spline           ├ snapshot refresh ≥ 30 ms         ├ FIFO of arrived 'P' frames  │
 │   ├ green = clip(round(path[idx]))                   ├ packet = prev snapshot,          ├ apply one per iteration     │
 │   ├ bounds.py: flags on (P+S)/2, ±T, counters          |g−b|, fresh flags               ├ clamp to pane − 28          │
 │   └ end of path → new seeds from the last point      └ network delay (log-normal) ──┐   └ 30 ms idle → (0,0) option   │
 └───────────────────────────────────────────────────────────────────────────────────────│────────────▲─────────────────┘
                                                                                         ▼            │ 'P' (13 B)
         in-process: SimBackend ─► ChaseEnv (obs builder, command clock, credit-aligned reward, oracle)   │
         over TCP:   chase/sim/server.py (stub on :6102, exact 20/13/17-byte frames) ◄──► TcpBackend / run_live.py
         offline:    ReplayBackend (parquet session logs → deterministic replay)
```

Each of the app's clocks is an independent event source with its own period, phase and jitter. The twin processes events in time order (ties: UI before RX before TX), so duplicated and skipped observations, the stale snapshot, queue build-up and phase drift all emerge from the model rather than being added afterwards.

**Timing and noise model** (`configs/sim_profiles.yaml`; ranges are sampled per episode)

| Source | `nominal` | `harsh` (training range) | `ood` (evaluation only) |
|---|---|---|---|
| UI tick period / jitter σ | 5.5 ms / 0.3 ms | 5–9 ms / 0–1 ms | 9–10 ms / 1–1.5 ms |
| UI-thread stalls | p 0.1 %/tick, 10–40 ms | p 0.5 %, 10–60 ms | p 1 %, 40–80 ms |
| Junction pause | 1 tick | 1–3 ticks | 3–5 ticks |
| TX packet period / jitter | 6.5 / 0.2 ms | 5.5–9 / 0–1 ms | 9–10 / 1–1.5 ms |
| Snapshot refresh (packet carries the previous one) | 36 ms | 30–40 ms | 40–50 ms |
| RX apply floor | 5 ms | 5–8 ms | 8–10 ms |
| Network one-way (log-normal) | 0.1 ms | 0.05–1 ms | 1–20 ms |
| Client compute (+ rare spikes) | 0.3 ms (+5–20 ms, p 0.1 %) | 0.2–3 ms (p 0.5 %) | 3–5 ms (+20–40 ms) |
| Packet drop / duplicate, command drop | 0 | 1 % each | 2 % each |
| Green observation noise | 0 | σ 0–1 px | σ 1–2 px |
| Semantics: strictness, end test, bytes 8–15 reading, TCP-speed-regenerates, pane size | nominal | each randomised | each randomised |

Two further profiles exist. `ideal` has no jitter and fixed phases; it is used for tests and the oracle. `vm` is nominal plus a 1–15 ms network hop. A `windows` profile will be fitted from real logs (§8).

**Fidelity checks** (what the twin can show without the real app):

| Check | Result | Source |
|---|---|---|
| The oracle knows the future path and the exact tick at which each command lands | **0.00 % Error at every wide cell** in `ideal` and `nominal` (96 paths × 3 cells). This validates the whole send → apply → score chain and the tick-level credit assignment used for the RL reward | `reports/results/wf4.md`, `chase/envs/NOTES_env.md` |
| Oracle at (500, 10) (±0.8 px), `ideal` | 1.07 %, **all** of it from the app's clamp: near the left/top edge the ideal blue position lies outside the reachable box. Elsewhere 0.03 % (one unknowable first tick per path) | `chase/envs/NOTES_env.md` |
| Structural replica of the path generator given the true seeds | Reproduces the twin's path to 1e-7 px | `chase/classical/NOTES_spline.md` |
| sysid + profile fit, dry run against the stub server | Packet period 6.51 ms (true 6.5), snapshot refresh 39.0 ms (36 ms threshold polled every 6.5 ms), bytes 8–15 read as abs-diff in 10/10 steps, idle jump after 44 ms | `chase/classical/NOTES_mvs.md` |
| Protocol and network behaviour | Stub ↔ client round trip, partial-frame stall, reconnect, replay determinism | `tests/net/` |
| Independent RE review | 5 claims re-derived; corrections folded in | `re/REVIEW.md` |
| **Against the real app** | **Not done yet** (no hardware) | §8 |

**Performance** (Apple M2 CPU; `scripts/bench_twin.py`, `chase/sim/NOTES_core.md`, `chase/rl/NOTES_residual.md`). The twin alone runs at 1.4·10⁵ packets/s (`nominal`, B = 64) and 3.8·10⁵ (B = 256). The environment with per-env Python `lead` controllers runs at 4.3–4.5k steps/s at B = 32. SAC training with full updates runs at ≈ 135 steps/s per run with five runs sharing the CPU, so 1 M steps take ≈ 2.2 h. The SAC update, not the simulator, is the bottleneck. Every run is reproducible from (config hash, seed). Eval seeds ≥ 100000 are never used in training.

---

## 5. POMDP formulation (as implemented)

**Hidden state.** The current path's seeds and spline, the index along it, N and Size, the phases of the UI, TX and RX loops, the snapshot buffer, the RX backlog (commands in flight), the blue position, and the RNG state of the next path.

**Observation** (`chase/envs/obs.py`, `chase/rl/features.py`). Everything is computed from packets and the client's own commands, never from the twin. It is normalised by quantities the client estimates itself: `v_ref` (px per distinct snapshot), 2T and Sg (from the Speed/Size the client set), and the pane size (from the observed extremes).
- Base block (56 features):
  - the last 8 distinct snapshots (dx, dy, age) relative to the newest one;
  - timing scalars;
  - the last 6 commands relative to the newest green, with their ages;
  - the fresh flags (ex, ey) and the recent flag fraction;
  - \|diff\|/2T;
  - 2T, Sg and Sg − 20;
  - the absolute green position relative to the pane (the paths are bounded);
  - steps since a detected junction.
- Residual extras (+48 → 104):
  - a 16-packet flag history;
  - ages of flag transitions and run lengths;
  - base-controller diagnostics (d̂, σ_d, horizon, σ, v̂, junction age, in-flight count);
  - the base's lead.
- Delay-aware layer (+6 → 110): d̂ and its spread in ticks, the in-flight count, the snapshot age, and the expected tick at which the command will land.
- Pure SAC uses 92 features (no base features).

**Action.** a ∈ [−1, 1]², tanh-squashed Gaussian.
- *Residual:* `cmd = base(t) + a · 0.5 · 2T`. The base is the `lead` controller's full command (forecast + Sg − 20 offset + clip). The correction is capped at half the box.
- *Pure:* `cmd = green + (Sg − 20) + a · (d_max · v_tick + 2T)`. The action is expressed in velocity units so that the ≈ 85 px lead needed at N = 100 is reachable (`plans/10` B4).
- *Gate* (implemented, not yet trained): a third component g < 0 re-sends the previous command, so the agent decides whether a new command is worth sending.

**Step semantics.** There are two modes (`chase/envs/chase_env.py`):
- *packet-step*: one step per received packet (≈ 6.5 ms);
- *command clock*: one step per client slot, every 5.5 ms. The step sends exactly one 'P' command, then takes in every packet that arrived before the next slot (0, 1 or 2 packets).

All learned results use the command clock, because it is also what the live client does.

**Reward.** Per scored UI tick: `r = −1[flag] − λ((dx/2T)² + (dy/2T)²)`, with λ = 0.1, using the true centre differences. **Credit alignment:** command k receives the mean reward of the ticks during which k was the active blue position. This reward becomes final only after a later command has been applied, i.e. 8–14 steps after it was sent. A command that was never active (superseded in the queue) inherits the reward of the next scored command. The alternative reward, used as an ablation, is a proxy from the current packet's flags and \|diff\|, combined with n-step returns (n = 3 ≥ d_max in steps). That is what an agent could compute on the real app without the twin. Reported numbers are always Error %, never the return.

**Transition.** The twin's event model (§4). Paths run continuously, so a path end is `truncated` (the value is bootstrapped), never `terminated`. γ = 0.9, because one command only affects the next few ticks.

**Send gate / in-flight guard.** No new command is sent while more than one earlier command is unacknowledged (an acknowledgement is the blue value from bytes 8–15). Sends are at most every 5 ms and never more than 20 ms apart. The classical clients have always used this guard. In the RL environment it is being added now (§8).

### Where is the RL?

The blue dot has no inertia (the app writes the commanded position directly), and rewards are credited to the command that caused them. So **the core problem is a contextual bandit**: the best command depends on the current belief about the green's future position, and it hardly changes the future state. With γ = 0.9 the critic is mostly a regression of the immediate reward. We say this openly because it sets realistic expectations: on the forecasting part, a well-tuned predictor is a strong baseline, and RL can at best learn a better predictor and a better aiming point. The genuinely sequential parts are:

1. **Belief-state tracking after a junction (the main sequential part).** The green in each packet is 36–72 ms old, but the flags are fresh. Right after a junction the best command depends on a *belief* over the unseen new path, and each command also shapes which flags come back. A dedicated study (`reports/active_sensing.md`) quantified this: a Bayes hedge over the recovered path-generation rule removes 70–88 % of `lead`'s junction misses; conditioning on the flags of our own commands removes a further 35–55 %; deliberate probing (sacrificing accuracy now for information) adds only ≤ 0.08 pp, because every informative flag is itself a miss. So the case for RL here is a belief-state problem, not learned probing, and the strongest single step was a *structured* belief filter (`jpf`, §6).
2. **Queue dynamics.** Sending too often builds a queue inside the app and increases the latency of every later command (§4, §8). The decision *whether* to send is a real control input (the gate action).
3. **Timing.** Scoring runs on the app's UI clock, not the client's. Which tick a command lands on depends on the phase between clocks. A command clock that tracks this phase would help (§9).
4. **Identification.** Two identical commands in a row carry no information about the delay. The delay estimator needs distinct commands, and dithering to get them costs accuracy at small boxes.

---

## 6. Classical baselines

**The ladder** (`chase/classical/`). All controllers share one timing layer (`delay.py`) that uses only client-observable data:

- **Snapshot clock.** The client estimates the refresh period and timestamps each sample on the UI tick that drew it (accurate to −0.15 ± 1.6 ms). It rejects the app's uninitialised (0,0) snapshot, and it separates per-packet noise from real refreshes (the noise gate is calibrated online).
- **Delay estimator.** When a packet shows a command's value for the first time, that command's apply time is bounded to the interval since the previous packet. A robust intersection of these bounds gives d̂. On the 5.5 ms clock d̂ = 0.6 ms against a true 0.1 ms. With one command per packet, the send phase is locked to the packets, which leaves a ±3 ms ambiguity that no estimator can resolve.
- **Smith wrapper.** Forecasts at 4 × 4 quantile horizons (delay × hold) and picks the integer command that maximises the probability of landing inside the box.

On top of this layer sit the predictors:
- B0 echo;
- B1 `lead` (finite differences over the last two snapshots);
- B2 `poly`;
- B3 `abg`;
- B4 Kalman CA and constant-jerk (process noise scaled to the speed);
- B5 IMM;
- B6 `spline`: an exact inversion of the path generator. For fixed segment-length ratios the curve is linear in the four seeds, so the fit is a 4 × 2 least squares plus a search over the ratios and the tick index. It locks after about 5 snapshots, with an rms of 0.2–0.6 px;
- B7 `hedge`: a Monte-Carlo posterior over the next path at junctions, maximising the expected number of ticks inside the box.

The knobs were tuned by seeded random search on training seeds (`scripts/tune_filters.py`, `configs/classical_tuned.yaml`).

**Results grid** (mean Error % (pass %), 5.5 ms clock, 32 paths per cell; `reports/classical.md`; best per row in bold):

| profile | cell | echo | lead | poly | abg | kalman_ca | imm | spline | hedge⁶ |
|---|---|---|---|---|---|---|---|---|---|
| ideal | (100, 10) | 68.8 | 8.0 | **7.2** | 23 | 10.1 | 10.0 | 33.6 | 28.5 |
| ideal | (200, 50) | 32.1 | **1.64** (28) | 1.80 | 1.93 | 3.05 | 2.82 | 12.5 | 12.2 |
| nominal | (100, 10) | 65.3 | **8.29** (0) | 9.27 | 16.1 | 10.2 | 10.6 | 30.8 | 30.8 |
| nominal | (200, 50) | 39.1 | **1.87** (25) | 1.99 | 2.03 | 2.99 | 3.67 | 16.5 | 16.5 |
| nominal | (300, 25) | 39.7 | **1.18** (50) | 1.33 | 1.24 | 2.01 | 2.31 | 8.4 | 8.5 |
| nominal | (500, 100) | 59.4 | 2.33 | 2.81 | **2.21** (22) | 3.28 | 4.02 | 26.6 | 28.3 |
| nominal | (500, 10) | 99.9 | 90.5 | 91.0 | **82.8** (0) | 91.5 | 93.6 | 94.6 | 96.5 |

⁶ The `spline` and `hedge` rows in `reports/classical.md` predate a fix to the harness guard for controllers that do not report their own in-flight count. Re-run with the fixed guard on 96 paths (`reports/results/wf4.md`), `hedge` scores 1.94 % mean with the **highest pass rate of any method, 47 %**, at nominal (200, 50), but with a heavy tail (p95 7.7 % vs lead's 3.2 %). It scores 12.4 % at (100, 10) and 2.9 % at (300, 25). The `ideal` rows are packet-driven for these two controllers.

**Error budget** (nominal, 5.5 ms clock, `lead`; `reports/classical.md`, `reports/results/wf4.md`):

| cell | flagged ticks within ±5 ticks of a junction | within ±20 ticks | miss type: timing / forecast / dither-clip |
|---|---|---|---|
| (100, 10) | 7–10 % | 45–53 % | 16–18 % / 82–84 % / 0 % |
| (200, 50) | 5–7 % | **85–86 %** | 8–11 % / 89–92 % / 0 % |
| (300, 25) | 5–6 % | **79–83 %** | 7–8 % / 92–93 % / 0 % |

On the cells that are nearly solved, **most misses fall in the ±20-tick transient after a junction**. `reports/figures/report_error_vs_time_p1.png` shows one junction: the error stays near 0.2 × 2T mid-path, rises above the box edge ≈ 30 ms after the junction, and falls back ≈ 120 ms later. That is one snapshot age plus two new snapshots to re-estimate the velocity, 17 flagged ticks for `lead`. A back-of-envelope calculation agrees with the grid. At (200, 50) a path has 598 ticks, so 1 % is 6 ticks, while the transient costs ≈ 10 ticks, giving ≈ 1.7 %. At (100, 10), 1 % is 3 ticks, and in addition 50 % of the misses are mid-path forecast error: at an 85 px lead with 39 ms between samples, curvature is no longer negligible. At (500, 10) the ±0.8 px box needs the exact integer at the exact tick, and every causal filter scores 80–96 %.

**Why the simple lead beat the elaborate spline reconstruction.** B6 was the plan's primary weapon (`plans/10` A7). In principle the whole remaining path is determined once the model locks onto a new path. In practice:

1. **It locks after the damage is done.** The model needs about 5 snapshots (≈ 200 ms) on a new path. Most of the error is lost in the first ≈ 120 ms, when every causal method, the lead included, is equally blind.
2. **Its benefit falls where the lead is already good enough.** Mid-path, the lead's forecast error over a 66 ms horizon is a small fraction of a 25–45 px box. The exact model would help only at the sub-pixel cells, and there the ±1 ms uncertainty in delay and phase still decides which tick the command lands on.
3. **Model mismatch has a large cost.** The exact model depends on unconfirmed internals of NI's fit (knots, endpoints). Identifying the tick index from positions is fragile: smoothness cannot tell the tick period from its multiples, and a young model's forecast miss looks exactly like a one-tick phase error. So the controller often falls back to a polynomial, and failures turn into whole bad paths. This explains the high pass rate together with the heavy tail.
4. **It is expensive to compute.** A refit takes 5–15 ms, longer than the 5.5 ms clock. On the stub server, `hedge` missed 10 % of its clock ticks (`chase/classical/NOTES_mvs.md`).

The Kalman family was 1–3 points behind `lead`. The constant-jerk model is clearly worse, because its jerk state amplifies the U(0, tick) sample-timing noise over a 66 ms horizon. The IMM does not pay for itself, because the misses it could fix are only 5–10 % of the total. Deployable classical client: `lead` on the 5.5 ms clock with the in-flight guard, packaged in `scripts/run_live.py`.


### 6.1 `jpf`: a particle filter over the recovered path-generation rule

The error budget says the loss sits right after junctions. The binary says exactly how a new path is made: it starts at the last point of the old path and passes through three points drawn uniformly in the pane, smoothed by a least-squares cubic B-spline (§2, row 4). `jpf` (junction particle filter; `chase/classical/junction_pf.py`, study in `reports/active_sensing.md`) uses that rule as a prior:

1. **Between junctions** it is `lead`.
2. **Predicting the junction.** A path lasts ≈ 3N − 2 UI ticks. From the tick clock and junction spacing seen so far, `jpf` predicts when the current path ends and where (p0, from its forecast of the old path), with an uncertainty that it tracks from its own prediction errors.
3. **Inside a window around the predicted junction** it keeps a few hundred particles, each a plausible new path (three random seeds, the exact spline construction, its own junction time), and commands the integer blue position that maximises the probability of being inside the box across particles.
4. **Evidence.** Particles are reweighted by every new snapshot of the new path and by every fresh flag, attributed to the blue that was active and the UI tick it scored.
5. **Hand-back** to `lead` when the posterior is tight and enough snapshots of the new path have arrived.

Cost: 0.25–0.32 ms per command outside the window, 0.75–0.9 ms inside (p99 ≤ 1.6 ms).

| nominal (`reports/results/jpf.md`) | `lead` | `jpf` | pass % lead → jpf | junction misses (ticks 0–39) | `jpf` given true timing |
|---|---|---|---|---|---|
| (200, 50) | 1.86 | **0.84** | 21 → 62 | 10.3 → 2.6 | 0.29 |
| (300, 25) | 1.38 | **0.54** | 36 → 78 | 10.7 → 2.2 | 0.27 |
| (100, 10) | 8.01 | 5.98 | 2 → 12 | 12.1 → 4.3 | 4.48 |
| (500, 100) | 1.68 | 1.34 | 14 → 49 | 16.6 → 9.1 | 0.87 |

All four gains are significant (paired 95 % CIs exclude zero). Estimating the junction timing instead of being given it costs 0.3–0.5 pp: at window entry the junction time is off by a median 1.5–5.4 ticks and p0 by 8–23 px, mostly because UI stalls make path durations vary. **Under harsh timing** those stalls add 70–280 ms per path and the junction clock cannot anchor: `jpf` is roughly level with `lead` at (200, 50) and (300, 25) and worse at (100, 10) (`wf4c.md`: 6.34 vs 4.96 %).

---

## 7. Soft Actor-Critic

**Pure-PyTorch implementation** (`chase/rl/`). SAC v2 with automatic temperature, twin critics, Polyak targets and a tanh-Gaussian actor with a numerically stable log-probability. There is no RL library. Transitions are stored with γ^m, so 1-step and n-step targets share one code path. Truncations bootstrap. Observations are normalised at sample time with running statistics, and the normaliser is baked into the exported TorchScript actor.

**Sanity checks** (`chase/rl/NOTES.md`):
- Pendulum-v1: **−192 at 10k steps** (threshold −200), best −171 at 26k.
- 1-D toy "lead" task: mean \|err\| **0.017**, against 0.011 for the optimal lead and 0.110 for echo; the learned lead is linear in velocity.
- Single-observation CPU inference of the scripted actor: 0.014 ms (budget 0.3 ms).

**Residual SAC** (`chase/rl/residual.py`, `configs/sac_residual.yaml`):

- **Zero-initialised output layer.** The deterministic action at step 0 is exactly 0, so the commands are bit-identical to the base's (tested).
- **Critic warm-start.** For 50k steps the environment is driven by a = 0 + N(0, 0.3), and only the critic is updated. The actor starts learning with a critic that has seen data around the base.
- **Scale cap 0.5·2T, lr_actor 1e-4, UTD 0.5, target entropy −4, initial α 0.05, L2 penalty 0.005 on |a|².** With a correction range of 1.0·2T and UTD 1, the actor jumped to |a| ≈ 0.45 right after the warm-start, into regions the critic had never seen. Error rose from 2.2 % to 24 %.
- **The synced delay-estimator bug.** The base estimates its delay by matching the blue value it sees against the commands *it* issued. The residual changes the command that is actually sent, so the matching silently failed. A constant offset of −0.1·2T caused 1220 unmatched packets out of 1230 and pushed d̂ from 0.7 to 14 ms. The base's own Error % rose from 2.30 % to 6.45 %. That is why the first three sanity runs all finished *worse* than their base. The fix (`sync_base`) writes the command actually sent back into the base's log. With it, the same offset costs 2.33 %.

| 50k-step sanity run (nominal (200, 50), base 1.99 % on the final seed) | final Error % |
|---|---|
| scale 1.0, warm σ 0.1, lr_a 3e-4, UTD 1, no sync | 11.16 |
| + warm σ 0.3, L2, lr_a 1e-4 | 4.98 |
| + scale 0.5, UTD 0.5 | 6.81 |
| **+ `sync_base` (the defaults since)** | **1.95** |

(`chase/rl/NOTES_residual.md`, `runs/registry.csv`.)

**Delay-aware layers** (`chase/rl/delay_aware.py`, `aux_head.py`):
1. State augmentation with d̂, its spread, the in-flight count, the snapshot age and the expected landing tick.
2. Credit-aligned reward vs proxy reward + n-step (n = 3).
3. An auxiliary head on the actor's trunk that forecasts the green displacement at 1, 2, 4 and 8 ticks after the newest snapshot. It is trained on labels from the twin; on the real app the labels would come from later snapshots.

A 20k-step check gave 1.93 % against a base of 1.99 % (paired, 96 paths): no difference beyond noise yet.

**Training setup.** Nominal profile, cell (200, 50), 5.5 ms command clock, B = 32 environments, 1 M steps, 256-256 MLPs, batch 256, γ 0.9, buffer 1 M. Evaluation every 25k steps (32 paths, seed 100000). Final evaluation on 96 paths (seed 100001). Three seeds for residual SAC, one for pure SAC.

**Results** (unified evaluation `scripts/evaluate.py`, 96 paths per cell, paired over paths; `reports/results/wf4.md`):

| nominal | lead (grid) | base in env | residual s0 / s1 / s2 | residual mean ± sd | pure SAC | oracle |
|---|---|---|---|---|---|---|
| (200, 50) mean % | 1.74 | 1.81 | 1.53 / 1.40 / 1.49 | **1.47 ± 0.06** | **1.28** | 0.00 |
| (200, 50) pass % | 28 | 23 | 29 / 34 / 30 | 31 ± 2 | 36 | 100 |
| (200, 50) p95 % | 3.18 | 3.22 | 3.01 / 2.84 / 3.05 | — | 2.55 | 0.00 |
| Δ vs lead, pp [95 % CI] | — | +0.07 [−0.19, +0.31] | −0.21 [−0.44, +0.01] / **−0.35 [−0.58, −0.12]** / **−0.25 [−0.49, −0.02]** | — | **−0.46 [−0.69, −0.26]** | −1.74 |
| (300, 25) off-cell mean % | 1.42 (abg 1.39) | 1.64 | 1.50 / 1.56 / 1.56 | 1.54 ± 0.03 | 2.10 | 0.00 |
| (100, 10) off-cell mean % | 9.71 | 9.62 | 13.09 / 12.21 / 11.90 | 12.40 ± 0.50 | 19.89 | 0.00 |

Training curves: `reports/figures/report_training_curves.png`. All three residual seeds are below the base from the first evaluation after the warm-start onwards.

**Reading the numbers.**
- On the cell it was trained on, residual SAC improves on its own base by 0.34 pp (19 % relative) for every seed. It is also better than the best deployable classical client, significantly so for 2 of 3 seeds.
- The shape of the error budget does not change: 85 % of the residual's misses are still in the post-junction transient. The residual *shortens* the transient (15 against 17 flagged ticks in `reports/figures/report_error_vs_time_p1.png`) and pays for it with slightly larger mid-path error.
- 5–7 % of its misses are ticks where the base alone would have been inside the box.
- Pure SAC is better still on its own cell (1 seed). It has its own snapshot history and a correction range large enough to learn a cell-specific forecaster.
- **Neither policy transfers.** Off-cell, both are worse than the classical controller: residual 12.4 % and pure 19.9 % at (100, 10), against 9.7 % for `lead`. Multi-cell training with domain randomisation is queued.

**Ablations of the delay-aware layers** (`reports/results/ablations.md`; nominal, on the training cell, 96 paths, one seed each unless noted):

| variant | (200, 50) | (100, 10) |
|---|---|---|
| residual on `lead` (baseline; 3 seeds at (200, 50)) | 1.50 ± 0.06 | 6.71 |
| + delay features (layer 1) | 1.41 | 7.20 |
| + delay features + auxiliary forecast head (layers 1 + 3) | 1.45 | 6.46 |
| proxy reward + 3-step returns instead of credit alignment | 1.60 | 7.74 |
| base alone (`lead` in the env) | 1.72 | 9.90 |

The delay-aware layers make no difference beyond seed noise. The proxy reward is worse on both cells, which supports the credit-aligned reward.

**Residual SAC on `jpf`, trained across cells and timing profiles** (`configs/sac_residual_jpf.yaml`, `chase/rl/NOTES_residual_jpf.md`). Base `jpf`; cells (200, 50) / (100, 10) / (300, 25) sampled per episode; profiles nominal 0.6 / harsh 0.3 / vm 0.1 (harsh mixed in after 15 % of training); in-flight guard on; `jpf`'s internal state (predicted ticks to the junction, p0, posterior spread, in-window flag) and the last 8 flag pairs as extra inputs; off-centre penalty switched off inside the junction window; 3-step returns. 1 M steps, ≈ 1.7 h per run. A control run uses the same setup on `lead`.

| `reports/results/wf4c.md` (96 paths) | `jpf` in env | SAC on `jpf` s0 / s1 | `lead` in env | SAC on `lead` |
|---|---|---|---|---|
| nominal (200, 50) | **0.85** | 1.11 / 0.96 | 1.72 | 1.59 |
| nominal (300, 25) | 0.86 | **0.63** / 0.76 | 1.43 | 1.29 |
| nominal (100, 10) | 9.62 | **6.37** / 7.25 | 9.90 | 8.34 |
| harsh (200, 50) | **4.10** | 4.26 / 4.40 | 4.40 | 4.31 |
| harsh (300, 25) | **3.10** | 5.42 / 7.22 | 3.10 | 4.66 |
| harsh (100, 10) | **9.38** | 10.27 / 10.57 | 9.52 | 10.85 |

- **Nominal:** the residual on `jpf` is the best method at (300, 25) and (100, 10) (both seeds improve on `jpf`), and slightly worse than `jpf` at (200, 50).
- **Base matters:** SAC on `jpf` beats SAC on `lead` in every nominal cell.
- **Harsh:** the learned correction does not generalise to stall-heavy timing; it is worse than its base on every harsh cell. This is not a guard artefact: changing how the guard counts in-flight commands moves the SAC by at most a few tenths of a point and never makes it better than its base (`reports/results/guard_{ack,controller,auto}.md`).

---

## 8. Robustness and sim-to-real

**Profiles.** Training and evaluation use `ideal` → `nominal` → `harsh` (the full training ranges) → `ood` (outside the training ranges, evaluation only), with `vm` for a networked client (§4). The valid harsh results so far are the classical clients with the guard (`reports/results/wf4.md`): `lead` scores 4.96 % at (100, 10), 2.31 % at (200, 50) and 2.14 % at (300, 25). **Caveat:** the evaluator resets the twin once per cell, so each harsh cell is a *single* draw of tick period, RX floor and noise, not an average over the profile. (100, 10) scores better in harsh than in nominal because this draw has a slower UI tick, which slows the green down. Averaging over several episodes per cell is a planned follow-up.

**The in-flight guard finding.** The harsh profile allows an RX apply floor of 5–8 ms, i.e. longer than the 5.5 ms command clock. In that case every command waits in the socket buffer behind the previous ones and lands later and later. We found this twice, both times during evaluation:

1. **Classical harness.** Controllers that do not report an in-flight count were never throttled. Their true delay grew to 350–1400 ms, and they scored 90–100 % on the harsh 5.5 ms rows. The fix is a client-side acknowledgement guard (`eval_grid.AckGuard`): bytes 8–15 acknowledge commands; a run of identical commands drains at most one per packet; sends are at least 5 ms apart and at most 20 ms apart. After the fix the true delay was 1–8 ms and, for example, `echo` at harsh (200, 50) went from 99 % to 9.4 % (`chase/classical/NOTES_mvs.md`). The same guard is in the live client.
2. **RL environment.** `ChaseEnv` sends one command per slot with no guard, so in `harsh` even the oracle scored 98.5 %. The harsh SAC rows in `wf4.md` are therefore **invalid** and marked as such. The fix adds the same `AckGuard` to the environment (on by default with the command clock; withheld steps inherit the reward of the command that stays active). With it the harsh oracle drops from 98.5 / 99.3 / 99.6 % to **4.87 / 2.07 / 1.17 %** at (100, 10) / (200, 50) / (300, 25) (`reports/results/wf4b.md`), and all later training uses the guard.

A third finding came out of the final comparison: under harsh timing the *same* controller scores ≈ 2 pp worse inside the environment than through the deployable client's route (`jpf` 4.10 vs 2.19 % at (200, 50); `lead` 4.40 vs 2.31 %). We tested the obvious suspects and ruled out (1) different timing draws (identical in both routes) and (2) how the guard counts unacknowledged commands (`reports/results/guard_*.md`). **The cause was a bug** (found overnight, `chase/envs/NOTES_harsh_anomaly.md`): the environment clipped every command to a *fixed* box sized for the nominal 1520 px pane, while `harsh` randomises the pane width (1200–1900 px). On a wide pane the blue stuck at x = 1492 while the green moved past it; the client route was unaffected because its controllers grow the box with the furthest green seen. The same fixed box was in the live SAC client, so a real screen wider than 1520 px would have hit it. After the fix the harsh-profile oracle drops from 6.22 % to 0.01 % on the affected cell and `lead` scores 1.14 % in the environment vs 1.00 % in the client route. All earlier harsh environment-route rows (SAC, `env:jpf`, oracle) are therefore invalid.

The lesson is also a result: **the rate at which commands are sent is part of the control problem**. The command clock is tuned against the app's RX floor. A clock at 5.0 ms (exactly the floor) already builds a 2–4 command backlog in `nominal` (`chase/envs/NOTES_env.md`).

**Windows bring-up plan** (`WINDOWS_README.md`, `plans/08-windows-bringup.md`); about one hour on the test machine:

1. **`scripts/sysid.py`** (≈ 8 min): `passive` (packet period, snapshot refresh, stalls, pane size), `step` (bytes 8–15 reading, command→effect delay), `idle` (does the 30 ms idle jump happen?). The `tolerance`, `rate` and `cspeed` experiments already run and log; their analysis still has to be written.
2. **`scripts/fit_profile.py`**: writes a `windows` profile. It fits the packet period, its jitter, the snapshot refresh, the bytes 8–15 reading and the idle jump. UI tick, the RX/network split, stalls and strictness are still copied from `nominal`. Stop condition: a packet period outside 5.5–9 ms or a refresh outside 30–40 ms means the recovered model is wrong.
3. Re-run the classical grid on the `windows` profile, **before** the live runs, so that the twin's prediction exists first. Pass criterion: live classical Error % within **±0.3 pp** of the twin.
4. **Live evaluation** with `scripts/run_live.py`: `lead`, `jpf`, `echo`, then SAC via `--policy sac --bundle deploy/<name>` (`chase/live/sac_policy.py`, `scripts/export_policy.py`). The live SAC client sends *exactly* the commands the evaluation environment sends (0 of 2,996 differ in the equivalence test) at ≈ 1.0 ms per command (p50, half of it the base controller), with the in-flight guard on. Every session is logged to parquet and replays deterministically on the Mac.
5. Optional online fine-tuning. SAC is off-policy, so replaying real logs helps.

**Still assumed** (SPEC §8): the UI tick period (5.5 ms); `>` vs `≥`; whether a TCP speed change regenerates the path; the junction pause; NI's knot placement and endpoint handling; the pane size on the test machine; the default of the Testing/Learning toggle; the idle jump; the `0D 0A` desync. All are randomised in `harsh`, and all are on the sysid list.

---

## 9. Limitations and next steps

**Limitations**
- **No number in this report comes from the real application.** Everything is measured on a twin built from the recovered spec. The spec was independently reviewed, but its open items (timing constants, strictness, spline internals) are only assumed.
- **The < 1 % target is met on average only on some cells.** In nominal timing: (200, 50) 0.85 % (66 % of paths pass) and (300, 25) 0.63 % (78 %); not at (100, 10) (6.4 %), (500, 100) (1.3 %) or the sub-pixel (500, 10). In harsh timing no cell is below 1 %, but there the oracle itself is at 1.2–4.9 %, so the remaining gap to the best possible is small.
- **The learned correction does not generalise to harsh timing** (§7): SAC on `jpf` is worse than `jpf` alone under stall-heavy timing.
- Only two seeds for the `jpf`-based SAC, one seed per ablation, one seed for pure SAC.
- Harsh cells are single timing draws per evaluation episode set; the evaluator does not average over several profile draws.
- Two evaluation routes (deployable client vs training environment) differ by 0.1–0.5 pp in nominal and ≈ 2 pp in harsh for the same controller; every SAC comparison is paired with its own base in the same route.
- The live client's Error % is a proxy (flagged packets, not UI ticks). On Windows, the app's own display is the reference number.

**Next steps, in order of expected value**
1. **Windows bring-up** (≈ 1 h): sysid → `windows` profile → live `jpf` → live SAC. Everything is packaged (`WINDOWS_README.md`).
2. **Make `jpf`'s junction clock robust to UI stalls** (detect stall-lengthened paths from the packet timing and widen or re-anchor the window). This is `jpf`'s only weakness and the reason harsh timing is not better than `lead`.
3. **Harsh-robust residual SAC**: more harsh episodes, the guard counting that matches deployment, and a learned gate that switches the correction off when the base's timing is unreliable.
4. **Close the (100, 10) gap**: after the junction fix, the remaining error there is `lead`'s mid-path forecast at an 85 px lead; a structural path model mid-path is the next lever.
5. **A phase-locked command clock** for the sub-pixel (500, 10) cell, where tick jitter decides which tick a command lands on.
6. Learning Mode (the path plays back and forth): known-path playback is a separate and easier task.

---

## Appendix A — Reproducibility

`uv sync` first. All scripts read their numbers from `configs/`. Eval seeds are ≥ 100000.

| Table / figure | Command |
|---|---|
| Extraction and constant map (needs the vendor zip; outputs gitignored) | `uv run python re/tools/extract.py` · `uv run python re/tools/constmap.py --write` · `uv run python re/tools/looptrace.py re/extracted/vis/mp <loop>` |
| Tests (262) | `uv run pytest -q` |
| Twin throughput | `uv run python scripts/bench_twin.py --B 64 256 --profile ideal nominal harsh` |
| Path renders | `uv run python scripts/render_paths.py` |
| Oracle / echo / command-clock tables | `uv run python scripts/eval_policy.py --table --command-clock 5.5` · `--policy oracle --speed 500 --size 10 --command-clock 5.5` |
| Classical grid (§6) | `uv run python scripts/eval_classical.py --profiles ideal nominal harsh --clocks packet 5.5 --paths 32 --workers 8` |
| Classical tuning | `uv run python scripts/tune_filters.py` · `uv run python scripts/tune_spline.py grid` |
| SAC sanity | `uv run python scripts/sanity_pendulum.py` · `uv run python scripts/sanity_toylead.py` |
| Residual / pure SAC (§7) | `uv run python scripts/train_sac.py --config configs/sac_residual.yaml --seed {0,1,2} --steps 1000000` · `--config configs/sac_pure.yaml --seed 0` · `--speed 100 --size 10` for the (100, 10) run |
| Ablations | commands in `chase/rl/NOTES_delay_aware.md` |
| Unified evaluation (headline, §7) | `uv run python scripts/evaluate.py --methods lead abg hedge oracle sac:runs/<s0>,runs/<s1>,runs/<s2> sac:runs/<pure> --profiles nominal harsh --cells 200,50 100,10 300,25 --paths 96 --command-clock 5.5 --baseline lead --workers 2 --tag wf4` |
| Figures | `uv run python scripts/make_figures.py --runs runs/<ids> --prefix report_` · `--trace env:lead sac:runs/<s1> oracle --cell 200,50 --path 1 --prefix report_` |
| Live client (stub or real app) | `uv run python scripts/run_live.py --policy controller --controller lead --command-clock 5.5 --speed 200 --size 50 [--backend stub]` |
| Windows sysid / profile fit | `uv run python scripts/sysid.py all --host 127.0.0.1 --port 6102 --log runs/sysid` · `uv run python scripts/fit_profile.py --log runs/sysid` |

Run bookkeeping: `runs/registry.csv` (config hash, seed, commit, final metrics); every run directory has `config.yaml`, `meta.json`, `train.csv`, `eval.csv`, checkpoints and a TorchScript actor.

## Appendix B — Repository map

| Path | Contents |
|---|---|
| `plans/` | Design documents 00–10, critical review, build orchestration (`KICKOFF.md`) |
| `re/SPEC.md`, `re/REVIEW.md`, `re/traces/`, `re/tools/` | Recovered behavioural spec, independent review, loop traces, extraction tools (no extracted content) |
| `chase/protocol.py` | Frame codec (20 / 13 / 17 bytes, fixed-length, CRLF-validated) |
| `chase/sim/` | `path.py`, `bounds.py`, `timing.py`, `core.py` (VecTwin), `server.py` (TCP stub), `fake_twin.py` |
| `chase/envs/` | `ChaseEnv`, observation builder, credit-aligned reward, command clock, controller bank, backends (sim / TCP / replay) |
| `chase/classical/` | Delay and snapshot estimators, filters B1–B5, spline (B6) and hedge (B7), registry, grid evaluator with error budget |
| `chase/rl/` | SAC, networks, replay, normaliser, trainer, residual wrapper, features, delay-aware layers, auxiliary head |
| `chase/eval/` | Unified harness (common random numbers, paired bootstrap), metrics, plots |
| `configs/` | `spec.yaml`, `sim_profiles.yaml`, `classical_tuned.yaml`, `sac_*.yaml`, `env_default.yaml` |
| `scripts/` | Training, evaluation, figures, tuning, live client, sysid, profile fitting, benchmarks |
| `reports/` | `classical.md`, `results/{smoke,wf4}.md`, `figures/`, `overnight_log.md` |
| `WINDOWS_README.md` | Day-one runbook for the real app |

## Appendix C — Test counts

262 tests (`uv run pytest --collect-only -q`, 2026-09-25 evening): classical 58, sim 56, envs 47, rl 38, net 17, eval 16, live 11, protocol 11, analysis 8. Key properties tested:
- the exact tolerance table;
- spline endpoint and sample-count properties;
- event-time determinism under a seed;
- the stub server's partial-frame stall and reconnect;
- replay determinism;
- the credit-aligned reward against twin ground truth;
- a residual at step 0 equals its base;
- n-step targets checked by hand;
- auxiliary-head labels against independent twin truth;
- the live client's clock rate and guard throttling;
- live SAC commands identical to the evaluation environment's;
- the particle filter's posterior concentrating on the true seeds, and the flag likelihood matching the app's scoring rule;
- an evaluated cell staying pinned when a run was trained on a cell mixture.
