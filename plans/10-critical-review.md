# 10 — Critical Review of the Plan (RL-researcher pass)

Written after a second pass over the binary and the plan docs. Ordered by how much each point changes what we build.

## Part A — New facts from the binary (change the plan)

### A1. The play area, dot sizes and coordinate convention
From the front panel (`FPHb`), LabVIEW bounds are `(top, left, bottom, right)`:

| Object | Bounds | Meaning |
|---|---|---|
| `Pane 2` (tracking area) | (0, 538, 1159, 2044) | **≈ 1506 × 1159 px** play area. The saved seeds (x ≤ 1479, y ≤ 1116) fit inside it. The manual's 700 × 500 plot was a smaller screen |
| `Boolean` (green dot) | (373, 601, 409, 637) | **36 × 36 px** by default; `Button Size` is scaled by Object Size (%) |
| `Boolean 2` (blue dot) | (0, 0, 24, 24) | **24 × 24 px, fixed** |
| `Auto?` | button, top-left | the Testing / Learning mode toggle (labelled "Testing Mode" in the manual) |

Consequences:
- LabVIEW `Position` is the **top-left corner** of the control. If the bounds test compares the two Positions
  directly, then blue's centre is offset from green's centre by `(size_g − 24)/2` px, and the offset changes
  with Object Size. Our action transform must handle this; the simulator must implement the test exactly
  as the app does (P0 priority #1).
- Tolerance may be **tiny**: if 10 % means 10 % of 36 px, the green dot is ~4 px, smaller than blue. In that
  case "within bounds" can only be met by near-exact prediction with integer rounding. This makes the
  structure-exploiting predictor (A7 below) the primary weapon, not the Kalman filter.

### A2. Where the error is scored, and what an "attempt" is
> **Corrected by the full trace (re/SPEC.md §3):** the flags and Err_cnt are computed in the UI loop's 5 ms timeout case, i.e. **once per green tick**, and Error % resets at every path end. The transmit loop only *copies* the current flags into the packet. The rest of this section is kept for the record.

`Error X`, `Error Y`, `Diff Value` live in **L4 (the transmit loop)**; `Err_cnt` / `Total Counts` / `Error %` in the UI
loop. So the pass/fail test is evaluated **at each send instant on L4's timer**, not once per green tick.
- Every packet you receive *is* a scoring sample: **Error % = flagged packets / packets, per path**. We can
  reproduce the app's metric exactly, client-side, from the packets. That's the ground truth for both the
  simulator and the real runs. (Consistent with the display starting at 100 % before any command.)
- If L4 runs faster than L2, one missed green position is counted several times. Junction misses are
  therefore more expensive than one tick's worth.

### A3. A partial frame stalls the app for 25 seconds
L3 does fixed-length `TCP Read` with a **25 000 ms timeout**. A partial or malformed frame blocks the receive
loop until the timeout → the blue dot freezes → 100 % error for that path and probably the next. Rules:
every command is one `send()` of exactly 13 bytes, never split; never send anything after a suspected desync
without reconnecting.

### A4. `~Converter.vi` converts degrees to radians
So somewhere the app uses angles. Most likely the seeds (or the path) are generated in polar form
(random angle + radius from the previous point) rather than uniformly in the rectangle. If so the prior over the
next path is strong (bounded step length, uniform direction) and junction hedging can exploit it. P0 must settle this.

### A5. Mode enums (confirmed)
`State_enum = {init, event, graph_compute, Exit, Error}`; TCP loops = `{Init, TCP_Connect, TCP_Receive|TCP_Send, Exit, Error}`;
message loop = `{Init, Display, Exit, Error}`. Plain state machines, no surprises. The `.ini` also enables VI Server
over TCP, which could in principle automate Load/Save/mode from Python. Out of scope (and arguably not in the
spirit of the task).

### A6. Still unresolved, now with a plan
Mapping the diagram constants to their values needs the data-space layout (DSIM/TM80 offsets), which
pylabview only partly decodes. I've mapped the heap type IDs of every constant that matters
(Timer, waits, bytes-to-read, degree, ntimes, upper/lower limit); P0 finishes the value lookup. If it can't be
done statically, these become randomisation ranges and are measured on Windows (08).

### A7. The path may be *identifiable*, which changes the whole strategy
If the path is a degree-k B-spline through 4 seeds, resampled at N uniform parameter values, then after
about k + 2 distinct samples of a new path the **entire remaining path is determined** (up to integer rounding).
Forecast error then vanishes except in the first few ticks after a junction. That makes:
- **B6 (spline-aware fit) the primary predictor**, ahead of the Kalman family (which stays as the robust fallback);
- the residual uncertainty concentrated at **junctions + timing**, which is exactly the RL scope.
The plan had B6 as an optional item. It's now first-class.

## Part B — Weaknesses in the RL formulation

### B1. Be honest about where the "RL" is
With a teleporting blue dot and rewards re-aligned to the tick where the action landed, the problem is a
**contextual bandit**: the critic is a regression of the immediate reward and γ barely matters. Reviewers will
notice. The genuinely sequential parts are:
1. **Active sensing:** dithering commands (to identify delay from the blue echo) costs accuracy now and buys
   information later.
2. **Backlog dynamics:** if L3 applies commands one per iteration with its own wait, sending too often
   builds a queue and increases future latency. The decision *when/whether to send* is a real control input.
3. **Scoring on L4's clock**, not ours: the policy's timing matters, not just the target.

Recommendation: make the action **(Δx, Δy, send-gate)**, where the gate decides whether to transmit
this tick. This turns the problem into a proper MDP and directly attacks the backlog and scoring-clock
effects. Keep the pure "position only" variant as the ablation.

### B2. Relative-only observations throw away the prior
Paths are generated inside a bounded screen (and possibly with angles from the previous point). The
distribution of the next path depends on **absolute position** (curving back from edges). Add
`(x, y)/screen` to the observation.

### B3. Normalisation by tolerance breaks across sizes
At size 10 % the tolerance is a few pixels while velocity is tens of px/tick; at size 100 % the reverse.
Use two scales: motion features by `v_ref = path_length / N` (per-tick speed), error features by `tol`.
Feed both `v_ref` and `tol` as inputs.

### B4. Pure SAC's action range is too small at N = 100
Lead distance ≈ d · v ≈ 2 × 15 px = 30 px, but α · tol = 4 × 5 px = 20 px. Parameterise the action in
velocity units: `cmd = g + a · (d_max · v̂ + tol)`.

### B5. Exploration noise vs. required precision
SAC's target entropy of −2 keeps exploration noise at a sizeable fraction of the action range, which is far bigger than
the tolerance box. The critic sees almost no in-box samples early on, and learning stalls. Fixes: residual
formulation (small action range) as the default; lower target entropy (−4 … −6) for pure SAC; anneal.

### B6. Reward alignment on the real app is not free
In the simulator we know when a command landed. On the real app we infer it from the blue echo, which fails
when consecutive commands are identical (dither needed) or when L3 drops one. Without alignment use
n-step returns with n ≥ d_max. Both paths must be implemented and tested.

### B7. No oracle, no error budget
A researcher's first question: how far is each method from the best achievable? Add:
- **Oracle** policy (knows the future path and the exact landing tick) → the floor of the Error %.
- **Error budget**: decompose misses into forecast error, delay-estimate error, integer rounding and
  scoring-clock skew. It tells us where RL can and cannot help.

### B8. Junction hedging is a Bayes decision, not a regression target
Right after a junction the forecast is multimodal. Maximising P(inside box) under the seed prior is computable by
Monte-Carlo over plausible next paths (A4/A7). Build that as a classical "hedge" baseline; residual SAC then
has something meaningful to improve on.

### B9. Learning Mode is a separate task
Their evaluation might use the saved fixed path (Load). There, memorisation is legitimate: add a
"known-path" mode (fit the path once, then play it back with delay compensation). Evaluate on `aaa`/`bbb`.

### B10. Sim-to-real fitting must be automatic
Hand-tuning timing profiles on Windows day is slow. Write `fit_profile.py`: takes a real log, fits T₂, T₄,
delay and jitter distributions, and writes a `windows` profile. Then rerun the classical grid in minutes.

## Part C — Engineering gaps

| Gap | Fix |
|---|---|
| Client timing on Windows: Python `sleep` resolution is ~15.6 ms unless the timer period is raised | Event-driven client (block on `recv`), never sleep-based; `gc.freeze()`; pinned thread |
| Nagle on the **app** side may coalesce the 20 B packets when we don't send anything back | Sysid experiment: inter-arrival with and without commands; always keep a trickle of commands |
| Deterministic replay of real logs through the env | Log format (parquet); `ReplayBackend` for offline evaluation |
| A "minimum viable submission" gate is missing | Before any SAC: the live client + classical controller, tested end-to-end against the stub server and packaged to run on Windows day 1 |
| Run bookkeeping for 30+ training runs | `runs/registry.csv` (config hash, seed, commit, metrics); one script regenerates all tables |
| The narrative for the hiring panel | The report tells the story: analysis → RE → twin → classical → RL → real. Include a short demo recording |

## Part D — Reprioritised plan

1. **P0**: resolve A1 (bounds test + Position convention), A2 (scoring clock), A4 (seed generation), timers. These four decide everything.
2. **P1**: simulator with the L4-clock scoring and exact bounds test; stub server; `ReplayBackend`.
3. **P2**: `run_live.py` + B6 spline predictor + Bayes hedge + Kalman fallback + delay estimator = **MVS**.
4. **P3**: oracle + error budget; SAC core with the (Δx, Δy, gate) action; sanity checks.
5. **P4**: residual SAC (default), delay-aware layers; ablations.
6. **P5**: report. **P6**: Windows.
