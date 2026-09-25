# Chase the Dot: recovering the task, building a digital twin, and where RL helps

Technical report, CynLR "RL Problem Statement". Draft of 2026-09-25. Some experiments are still running; every number that is not final is marked `<!-- TODO -->` together with the file it will come from. All other numbers can be traced to a file in this repository, named next to each table.

---

## 1. Summary

**The problem.** A Windows LabVIEW application moves a green dot along random smooth paths. A client connected over TCP receives 20-byte status packets and sends 13-byte position commands for a blue dot. The goal is to keep the blue dot "on" the green one with **Error % < 1 %** in Testing Mode (random paths).

**What was built** (macOS, no Windows machine available so far):

1. **A behavioural spec recovered from the shipped binary** (`re/SPEC.md`). Every statement carries a confidence tag, and an independent re-derivation of five key claims is in `re/REVIEW.md`. Several facts differ from the manual, and these facts decide the problem (§2).
2. **A continuous-time digital twin** of the app's three unsynchronised loops (`chase/sim`). It includes timing and noise profiles, a TCP stub server that speaks the exact protocol, a Gymnasium-style vectorised environment, and an oracle. It runs at 1.4·10⁵ packets/s (§4).
3. **A classical ladder**: echo, finite-difference lead, polynomial, α-β-γ, Kalman (CA and constant-jerk), IMM, a structure-exploiting spline fit, and a Bayes junction hedge. All use online delay estimation, a Smith-style forecast horizon, and a client-side command clock with an in-flight guard (§6).
4. **SAC written from scratch in PyTorch**, plus residual SAC on the best classical base and delay-aware layers (§7). There is also a live client and a Windows bring-up kit (`WINDOWS_README.md`, `scripts/sysid.py`, `scripts/fit_profile.py`) (§8).

**Headline results** (twin, `nominal` profile, 5.5 ms command clock, 96 held-out paths per cell, common random numbers; mean Error % per path, with the share of paths below 1 % in brackets). Source: `reports/results/wf4.md` unless marked otherwise.

| cell (speed, size) | box ±2T | echo¹ | best classical | residual SAC (3 seeds) | pure SAC (1 seed) | oracle |
|---|---|---|---|---|---|---|
| (200, 50) | ±37.6 px | 39.1 | lead **1.74** (28 %) | **1.47 ± 0.06** (31 ± 2 %); its base 1.81 | **1.28** (36 %) | 0.00 |
| (300, 25) | ±24.4 px | 39.7 | abg **1.39** (31 %) | 1.54 ± 0.03² | 2.10² | 0.00 |
| (100, 10) | ±45.6 px | 65.3 | lead **9.71** (3 %) | <!-- TODO: numbers from reports/results/wf4b.md --> (training-time eval 7.15 % vs base 10.75 %, provisional³) | 19.89² | 0.00 |
| (500, 100) | ±8.0 px | 59.4 | abg 2.21 (22 %)¹ | not trained | not trained | — |
| (500, 10) | ±0.8 px | 99.9 | abg 82.8 (0 %)¹ | not trained | not trained | 4.88⁴ |
| harsh (200, 50) | ±37.6 px | — | lead 2.31 (22 %)⁵ | <!-- TODO: numbers from reports/results/wf4b.md --> | <!-- TODO: wf4b --> | <!-- TODO: wf4b --> |

¹ `reports/classical.md` (32 paths). ² A policy trained on (200, 50) and evaluated on a different cell (off-cell). ³ `runs/registry.csv`: final eval of the (100, 10) run inside the training environment. The base figure comes from a different seed, so the two numbers are not paired. ⁴ `chase/envs/NOTES_env.md` (32 paths; 1.07 % in `ideal`). ⁵ One timing draw per cell (see §8).

**Key insights**

- **The manual is not the task.** The packet's green position is 36–72 ms stale. Bytes 8–15 hold |green − blue|, not the blue position. Scoring happens on every 5 ms UI tick. The tolerance depends on *speed* as well as size: from ±45.6 px at speed 100 down to ±0.8 px at speed 500 / size 10. The scoring formula moves the perfect blue position to `Pb* = Pg + Sg − 20` rather than centring the two dots. Getting these facts right mattered more than any choice of learner.
- **Misses happen after junctions.** A new path starts with an unknown velocity. The client only sees the green 36–72 ms late, and commands take effect a few ms later again. For the best controllers, 83–86 % of flagged ticks fall within ±20 ticks of a path boundary. At speed 100 a path has 298 ticks, so 1 % allows 3 missed ticks, but the blind window is 5–15 ticks long. **For any predictor that only uses the packet green, < 1 % at speed 100 is not reachable.**
- **When to send matters as much as what to send.** Sending one command per packet (6.5 ms) leaves UI ticks without a fresh command. For the oracle at (500, 10) this costs 13.7 %; a 5.5 ms client clock brings it to 1.07 %. A 5.0 ms clock builds a queue in the app and pushes Error % to 73 %. Queue build-up also caused the two largest evaluation bugs we found (§8).
- **Simple beat elaborate.** A constant-velocity lead from the last two snapshots beat Kalman filters, the IMM and an exact spline reconstruction on mean Error %. The reason is that the losses sit in the post-junction window, where every causal model is equally blind (§6).
- **RL gives a real but modest improvement in the twin.** On the headline cell, residual SAC beats its own base by 0.34 pp (19 % relative) across all three seeds. Against the best deployable classical client the paired difference is −0.21 to −0.35 pp, and the 95 % CI excludes zero for 2 of 3 seeds. Pure SAC is best on the cell it was trained on (1.28 %) but does not transfer to other cells. With a teleporting dot and credit-aligned reward, the core problem is a contextual bandit. The sequential parts (active sensing with the fresh flags, queue control, timing) are where RL can still add value, and they are the next experiments (§5, §9).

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

1. **Active sensing.** The green in each packet is 36–72 ms old, but the flags are fresh. A command placed on purpose at an offset turns the binary flags into a measurement: the moment a flag changes reveals where the green is *now*. After a junction this is the only way to learn the new direction before the next stale snapshot arrives. It costs accuracy now in exchange for information later. The flag history and transition-age features exist for this. A dedicated study is running (<!-- TODO: active-sensing study results (reports/active_sensing.md) -->).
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

⁶ The `spline` and `hedge` rows in `reports/classical.md` predate a fix to the harness guard for controllers that do not report their own in-flight count. Re-run with the fixed guard on 96 paths (`reports/results/wf4.md`), `hedge` scores 1.94 % mean with the **highest pass rate of any method, 47 %**, at nominal (200, 50), but with a heavy tail (p95 7.7 % vs lead's 3.2 %). It scores 12.4 % at (100, 10) and 2.9 % at (300, 25). The `ideal` rows are packet-driven for these two controllers. <!-- TODO: optional full classical re-run with the fixed guard for spline/hedge rows -->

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

**Pending** (placeholders):

| Experiment | Status | Result |
|---|---|---|
| Residual SAC trained on (100, 10), unified eval | run finished; evaluation in wf4b | <!-- TODO: numbers from reports/results/wf4b.md --> |
| Harsh-profile rows for SAC / base / oracle with the in-flight guard in the env | fix in progress | <!-- TODO: numbers from reports/results/wf4b.md --> |
| Ablation: residual + augmentation (layer 1), (200, 50) / (100, 10) | (100, 10) finished (training-time eval 7.41 %); (200, 50) training | <!-- TODO: numbers from the ablation evaluation --> |
| Ablation: + auxiliary forecast head (layers 1 + 3), both cells | training | <!-- TODO: numbers from the ablation evaluation --> |
| Ablation: proxy reward + n-step (n = 3) vs credit-aligned, both cells | training | <!-- TODO: numbers from the ablation evaluation --> |
| Active-sensing study at junctions | running | <!-- TODO: reports/active_sensing.md --> |
| Retrain with the in-env guard + domain randomisation; multi-cell policy | queued | <!-- TODO --> |

---

## 8. Robustness and sim-to-real

**Profiles.** Training and evaluation use `ideal` → `nominal` → `harsh` (the full training ranges) → `ood` (outside the training ranges, evaluation only), with `vm` for a networked client (§4). The valid harsh results so far are the classical clients with the guard (`reports/results/wf4.md`): `lead` scores 4.96 % at (100, 10), 2.31 % at (200, 50) and 2.14 % at (300, 25). **Caveat:** the evaluator resets the twin once per cell, so each harsh cell is a *single* draw of tick period, RX floor and noise, not an average over the profile. (100, 10) scores better in harsh than in nominal because this draw has a slower UI tick, which slows the green down. Averaging over several episodes per cell is a planned follow-up.

**The in-flight guard finding.** The harsh profile allows an RX apply floor of 5–8 ms, i.e. longer than the 5.5 ms command clock. In that case every command waits in the socket buffer behind the previous ones and lands later and later. We found this twice, both times during evaluation:

1. **Classical harness.** Controllers that do not report an in-flight count were never throttled. Their true delay grew to 350–1400 ms, and they scored 90–100 % on the harsh 5.5 ms rows. The fix is a client-side acknowledgement guard (`eval_grid.AckGuard`): bytes 8–15 acknowledge commands; a run of identical commands drains at most one per packet; sends are at least 5 ms apart and at most 20 ms apart. After the fix the true delay was 1–8 ms and, for example, `echo` at harsh (200, 50) went from 99 % to 9.4 % (`chase/classical/NOTES_mvs.md`). The same guard is in the live client.
2. **RL environment.** `ChaseEnv` sends one command per slot with no guard, so in `harsh` even the oracle scored 98.5 %. The harsh SAC rows in `wf4.md` are therefore **invalid** and marked as such. The fix adds the guard to the environment (the gate action is its learned version), followed by re-evaluation and retraining under domain randomisation. <!-- TODO: numbers from reports/results/wf4b.md -->

The lesson is also a result: **the rate at which commands are sent is part of the control problem**. The command clock is tuned against the app's RX floor. A clock at 5.0 ms (exactly the floor) already builds a 2–4 command backlog in `nominal` (`chase/envs/NOTES_env.md`).

**Windows bring-up plan** (`WINDOWS_README.md`, `plans/08-windows-bringup.md`); about one hour on the test machine:

1. **`scripts/sysid.py`** (≈ 8 min): `passive` (packet period, snapshot refresh, stalls, pane size), `step` (bytes 8–15 reading, command→effect delay), `idle` (does the 30 ms idle jump happen?). The `tolerance`, `rate` and `cspeed` experiments already run and log; their analysis still has to be written.
2. **`scripts/fit_profile.py`**: writes a `windows` profile. It fits the packet period, its jitter, the snapshot refresh, the bytes 8–15 reading and the idle jump. UI tick, the RX/network split, stalls and strictness are still copied from `nominal`. Stop condition: a packet period outside 5.5–9 ms or a refresh outside 30–40 ms means the recovered model is wrong.
3. Re-run the classical grid on the `windows` profile, **before** the live runs, so that the twin's prediction exists first. Pass criterion: live classical Error % within **±0.3 pp** of the twin.
4. **Live evaluation** with `scripts/run_live.py`: `lead`, `abg`, `hedge`, `echo`, then SAC. <!-- TODO: SAC live packaging (run_live --policy sac, export bundle) in progress --> Every session is logged to parquet and replays deterministically on the Mac.
5. Optional online fine-tuning. SAC is off-policy, so replaying real logs helps.

**Still assumed** (SPEC §8): the UI tick period (5.5 ms); `>` vs `≥`; whether a TCP speed change regenerates the path; the junction pause; NI's knot placement and endpoint handling; the pane size on the test machine; the default of the Testing/Learning toggle; the idle jump; the `0D 0A` desync. All are randomised in `harsh`, and all are on the sysid list.

---

## 9. Limitations and next steps

**Limitations**
- **No number in this report comes from the real application.** Everything is measured on a twin built from the recovered spec. The spec was independently reviewed, but its open items (timing constants, strictness, spline internals) are only assumed.
- **The < 1 % target is not met on average.** The best means are 1.28–1.47 % at (200, 50) with 31–36 % of paths passing, ≈ 7–10 % at (100, 10), and ≈ 83 % at (500, 10). The oracle shows the twin is not the limit: the limit is the information the client receives. With stale green only, < 1 % at speed 100 is not reachable (§6).
- SAC was trained on one cell per policy and does not transfer. Pure SAC has a single seed. The ablations are still running.
- The harsh rows are single timing draws. The SAC harsh rows are invalid until wf4b.
- There are two evaluation routes. The grid route (deployable client, with guard) and the environment route (no guard) differ by ≈ 0.1–0.5 pp for the same controller. Every SAC comparison is therefore paired with its own base in the same route, and also reported against the grid-route classical client.
- `spline`/`hedge` were not re-tuned after their estimator redesign and are too slow for the live clock.
- The live client's Error % is a proxy (flagged packets, not UI ticks). On Windows, the app's own display is the reference number.

**Next steps, in order of expected value**
1. wf4b: guard in the environment, harsh re-evaluation, the (100, 10) residual (<!-- TODO: numbers from reports/results/wf4b.md -->).
2. **Active sensing at junctions** with the fresh flags. This is the only route below the ≈ 3–5 % information floor at speed 100, and the natural scope for the residual policy.
3. **Gate action + domain randomisation + multi-cell training**, so that one policy covers the grid and learns when to send.
4. **A phase-locked command clock.** In `nominal`, the oracle's remaining 4.9 % at (500, 10) is tick jitter moving ticks across a fixed-phase slot. An adaptive clock is classical work that helps every method.
5. **Windows sysid → `windows` profile → live classical → live SAC → optional fine-tune from real logs.**
6. Learning Mode (the path plays back and forth): the structural model of the first pass predicts every later pass exactly, so known-path playback is a separate and easier task.

---

## Appendix A — Reproducibility

`uv sync` first. All scripts read their numbers from `configs/`. Eval seeds are ≥ 100000.

| Table / figure | Command |
|---|---|
| Extraction and constant map (needs the vendor zip; outputs gitignored) | `uv run python re/tools/extract.py` · `uv run python re/tools/constmap.py --write` · `uv run python re/tools/looptrace.py re/extracted/vis/mp <loop>` |
| Tests (215) | `uv run pytest -q` |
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

215 tests (`uv run pytest --collect-only -q`, 2026-09-25): sim 56, classical 48, envs 39, rl 30, net 17, eval 14, protocol 11. Key properties tested:
- the exact tolerance table;
- spline endpoint and sample-count properties;
- event-time determinism under a seed;
- the stub server's partial-frame stall and reconnect;
- replay determinism;
- the credit-aligned reward against twin ground truth;
- a residual at step 0 equals its base;
- n-step targets checked by hand;
- auxiliary-head labels against independent twin truth;
- the live client's clock rate and guard throttling.
