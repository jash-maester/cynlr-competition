# 00 — Reverse Engineering the App

## Status legend
- ✅ **Confirmed** from the binary
- 🟡 **Strong inference**: the name or structure is visible, but the value or wiring hasn't been traced yet
- ❓ **Open**: to be extracted in P0

## How the binary is packaged

```
Chasing_the_Dot_pkg.zip
 └─ pool/dotchasingproblem_1.0.0-3_windows_x64.nipkg      (Debian-style `ar` archive)
     └─ data.tar.gz → ProgramFiles/Chase_the_Dot/
         ├─ Cy_RL_PS.exe      PE32+ x64, LabVIEW 2023 runtime app (1.2 MB)
         │   └─ RSRC "LVAR" container @ 0x4A478
         │       └─ LVzp "embdZip"  (XOR-scrambled zip; pylabview descrambles it)
         │           ├─ MP_RL_problem.vi        ← the whole app (497 KB)
         │           ├─ Controls/*.ctl          State_enum, TCP_Receiver_State, TCP_Transmitter_State, Message_state
         │           ├─ SubVIs/                 Load_pop_up, Save_pop_up, Num to string array, ~Converter
         │           └─ vi.lib/                 1D B-Spline Fit, B-Spline Fit_nD, Ramp Pattern by Samples, …
         ├─ Cy_RL_PS.ini      DebugServerEnabled=True, DebugServerWaitOnLaunch=True
         └─ data/aaa, data/bbb   saved paths (big-endian: count=4, then 4×(i32 x, i32 y))
```

**Why recovery is possible:** the app was built with debugging enabled, so the **block diagram (`BDHb`) was
not stripped**. pylabview turns it into about 7 MB of XML covering every node, wire and structure. The constants are in the
default-data section (`DFDS`).

Tooling so far: `pylabview` (open-source parser), plus our own `bdgraph.py` (rebuilds the wiring graph from
the XML) and `outline.py` (lists the structures inside each loop). In P0 these move into `re/` in the repo
so extraction can be rerun.

## App architecture (✅ loop structure, 🟡 roles, which come from the names inside each loop)

```
[L1] UI EVENT LOOP        Event structure: Load / Save / Help / Exit / value-changes, Error % display
[L2] graph_compute LOOP   Random(0-1) → Seed Positions → 1D B-Spline Fit(degree) → Interpolate 1D(ntimes)
                          → Ramp Pattern by Samples → Generated Points → Timer-driven index++ →
                          GREEN.Position, Ball_Bounds, Err_cnt / Total Counts → Error %
[L3] TCP RECEIVE LOOP     TCP Listen :6102 → TCP Read(bytes, mode standard, 25 000 ms timeout)
                          → 'C': set Object Speed/Size (range-checked) ; 'P': x-y → BLUE.Position
[L4] TCP TRANSMIT LOOP    Tick Count + Wait(ms) → read GREEN/BLUE Position → Diff Value
                          → Error X / Error Y → Num to string array → TCP Write (20 B)
[L5] MESSAGE LOOP         displays TCP Msg / System Messages
Loops communicate via queues (TCP Q, Graph Queue, Msg_Q) and notifiers.
```

## Constants recovered so far (✅ values present; 🟡 not yet linked to the nodes that use them)

| Value | Likely role |
|---|---|
| `U16 6102` | TCP port |
| `U32 200` | default Object Speed |
| `25000` (label) | TCP Read timeout, ms |
| `U32 30000`, `400`, `50`, `30`, `20`, `4`, `3`, `2` | timers / waits / sizes (❓ which is which) |
| `DBL 0.01`, `0.1`, `2.5`, `100`, `50.2556`, `2`, `1` | size-% scaling, spline params, bounds (❓) |
| `dim 4` | 4 seed points per path |
| Strings | `"C"`, `"P"`, `"Sent values are out of range."`, `"!!!! Out of Screen Bound !!!!"`, `"The TCP data sent is of wrong byte length or the 'C' or 'P' sent is wrong…"` |

## What the simulator needs, and whether we have it

| Item | Status | Why it matters |
|---|---|---|
| Packet layouts and byte order | 🟡 big-endian (LabVIEW default, and the saved files use it) | Protocol codec |
| Seed generation (range, count=4, is P₀ = previous end?) | ❓ | Path distribution; behaviour where one path hands over to the next (junctions) |
| B-spline degree and parameterisation; Interpolate 1D method / ntimes | ❓ | Exact path shape, and how speed varies along it |
| How Speed N maps to samples per path | 🟡 Ramp Pattern by Samples (N points) | Green speed per tick |
| **L2 tick period** (green update rate) | ❓ | Sets the time scale of everything |
| **L4 send period** | ❓ | Observation rate relative to green updates |
| L3 read behaviour (blocking? one command per iteration?) | ❓ | Command backlog and latency |
| `Ball_Bounds` formula vs Object Size | ❓ | Tolerance box → the reward |
| Whether `Position` is the top-left corner or the centre, and the effect of `Button Size` | ❓ | Offset between the two dots when their sizes differ |
| How Error X/Y is computed (`Diff Value` vs bounds; strict or ≤) | ❓ | Exact reward boundary |
| How Err_cnt / Total Counts are counted and reset (per path? per tick? only while connected?) | ❓ | Exact metric |
| Screen bounds for `P` commands | ❓ | Action clipping |
| What happens to an out-of-range `C` | 🟡 rejected with a message | Env safety |
| DebugServerWaitOnLaunch | ✅ True | The app may hang at start-up → note for Windows setup |

## Additional facts from the review pass (see 10-critical-review.md)
- Play area `Pane 2` ≈ **1506 × 1159 px**; green dot 36 × 36 px default (scaled by Object Size); blue dot 24 × 24 px fixed.
  `Position` is the control's top-left corner → centre offset depends on size.
- Error X/Y are computed in **L4 (transmit loop)** → Error % = flagged packets / packets per path.
- L3 fixed-length `TCP Read` with a 25 s timeout → a partial frame freezes the app for 25 s.
- `~Converter.vi` = degrees→radians → seed/path generation probably uses angles.
- Enums: State {init, event, graph_compute, Exit, Error}; TCP loops {Init, TCP_Connect, TCP_Receive/Send, Exit, Error}.
- Heap type IDs of the key constants are mapped (Timer=645, degree=444, ntimes=425, waits=1475/1771/2243,
  bytes-to-read=1168/1280/1328/1444, limits=1536/1538); value lookup via the data-space layout is P0 work.

## P0 method (about 0.5–1 day)

1. **Map node IDs to functions.** Most primitives have no label, only a `primIndex`. Build a table from:
   (a) the labelled nodes (Add, Multiply, Random Number, …), (b) the terminal types and counts of each node,
   (c) the icon resource IDs. About 40 distinct primitives matter.
2. **Link constants to nodes.** Match `bDConstDCO` → data-space entries (DFDS/DSIM/TM80) by type and order.
   Cross-check with plausible values (for example, the port must be 6102).
3. **Trace dataflow** backwards from each output that matters: GREEN.Position, BLUE.Position, Error X/Y,
   Err_cnt, Wait(ms), then forwards from the TCP Read in L3.
4. **Write `re/SPEC.md`**, the formal behavioural spec: pseudocode for each loop, with every constant and
   a confidence level for each.
5. **Check against evidence we already have:** `data/aaa`/`bbb` must be valid seed arrays, and the paths
   rendered from them should look like the manual's "Paths Traced" plot (x range ≈ -100…700, y ≈ 0…500).
6. **Fallback:** anything that can't be resolved becomes a **domain-randomisation range** in the simulator
   rather than a fixed guess, and goes on the Windows measurement list (08).

## Ethics / hygiene
- Raw binaries and extracted VIs **stay out of git** (`.gitignore`) and are never shared.
- The write-up says how the simulator was built ("recovered from the binary, then checked against the real
  app") as a demonstrated skill, not something hidden.
