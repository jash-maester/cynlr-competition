# SPEC — Recovered behaviour of `Cy_RL_PS.exe` ("Chase the Dot", LabVIEW 2023)

Source of truth for the simulator. Every statement carries a tag:
✅ read directly from the wiring/constants · 🟡 inferred (unlabeled primitive, semantics from context/NI docs) · ❓ unresolved → simulator randomisation range + Windows sysid item.
Evidence: `re/traces/constants.md`, `re/traces/L3.md`, `re/traces/L4.md`, `re/traces/L2.md` (pending), tools in `re/tools/`.
Numbers are mirrored in `configs/spec.yaml`.

## 0. Architecture (live code only)

```
[UI]  whileLoop[169]  state machine {init, event, graph_compute, Exit, Error}
        event state = Event Structure [217] with a 5 ms TIMEOUT case            ← the green tick + SCORING
        graph_compute state = path generation (seeds → cubic B-spline → N samples)  (details: §2, pending L2 trace)
[RX]  whileLoop[2370] {init, Wait, Receive}: reads commands, writes Boolean 2.Position (blue)
[TX]  whileLoop[2200] {Init, TCP_Connect, TCP_Send, Error, Exit}: owns listener + accept, sends 20-byte packets
[MSG] whileLoop[14629]: log display only
DEAD: whileLoop[16257] ("graph_compute" copy, inside a disabled diagram frame) — ignore.
```
✅ Loop roles. All loops poll their Exit notifier with a 5 ms timeout each iteration (adds ≈5 ms per iteration when idle) ✅.

## 1. Geometry and coordinates ✅

| Item | Value |
|---|---|
| Play area (`Pane 2` content rect) | ≈ **1506 × 1159 px** (FPHb bounds (0,538,1159,2044)); actual size read once at start-up 🟡 (depends on window size on Windows) |
| Coordinates | pane pixels, origin top-left, y down; `Position` = **top-left corner** of a control |
| Green dot `Boolean` | default Button Size 36×36; **Button Size scaled by Object Size %** (formula: §2, pending) |
| Blue dot `Boolean 2` | Button Size **24×24, fixed** |
| Blue command clamp box | `[Left+28, Right−28] × [Top+28, Bottom−28]` of the content rect (constant (56,56)/2), computed once at init |

## 2. Path generation and green animation (🟡 pending `re/traces/L2.md`)

Known so far:
- Seeds: `Random Number (0-1)` scaled by the **Pane 2 bounds** (no literal multipliers) ✅; a for-loop with N=3 plus a `Position (0,0)` seed → 4 seed points 🟡; Load/Save files hold 4 points ✅.
- Curve: `1D B-Spline Fit.vi` with **degree 3**, parameter selection ring = 2 ✅(value)/❓(meaning); `Interpolate 1D.vi` method ring = 3, ntimes = 1 ✅(values)/❓(meaning); `Ramp Pattern by Samples.vi` generates the parameter ramp 🟡.
- Speed: `Object Speed (Samples/s)` ∈ [100, 500], default 200. Hypothesis: **N = samples per path**, one sample advanced per UI tick → path duration ≈ N × tick 🟡 (slider labels: 100 = Fastest, 500 = Slowest, consistent).
- Tick: the Event Structure timeout is **5 ms** ✅; the timeout case runs only when no other UI event arrived, and the case body (several property nodes) adds execution time → **green tick period ≈ 5–8 ms** 🟡 → randomise `T_tick ∈ [5, 9] ms`, jitter σ ≤ 1 ms.
- State cluster: `Timer` (init 500, const 1), `Incrementer` (1), `Forward` (True), `index` ✅ values / ❓ semantics (Forward suggests the path may be traversed forward and backward 🟡).
- Junction (end of path → new path), P₀' = last point?, pause?, Err_cnt reset per path? → ❓ pending L2.
- `~Converter.vi` (degrees→radians) exists; its use in seed generation ❓ pending L2.

## 3. Scoring (per UI tick, in the 5 ms timeout case) ✅ structure / 🟡 strictness

```
g' = (Pg + Sg) / 2        # Pg = green Position (top-left), Sg = green Button Size (per axis)
b' = (Pb + Sb) / 2        # Pb = blue Position, Sb = 24
D  = | g' − b' |          # per axis (prim#37 = Absolute Value 🟡)
T  = ( 0.1 · Size% + 56 · (1 − (Speed − 100) / 400) ) / 2.5      # per axis, same T for x and y ✅ constants, 🟡 algebra order
eX = D.x ?? T ;  eY = D.y ?? T           # ?? = '>' or '≥' ❓
Position Error LED = eX ∨ eY ;  Err_cnt += (eX ∨ eY) ;  Error % = 100 · Err_cnt / Total Counts
```
Consequences (derived):
- Condition for "inside" per axis: `| (Pg − Pb) + (Sg − Sb) | < 2T`  → the **target blue top-left is `Pb* = Pg + (Sg − Sb)`** with tolerance **±2T** on Pb.
- Tolerance table (2T on Pb, px):

| Speed \ Size | 10 | 50 | 100 |
|---|---|---|---|
| 100 (fastest) | 45.6 | 48.8 | 52.8 |
| 200 | 34.4 | 37.6 | 41.6 |
| 300 | 23.2 | 26.4 | 30.4 |
| 500 (slowest) | 0.8 | 4.0 | 8.0 |

  So difficulty has two regimes: **fast motion with a wide box** (speed 100) and **slow motion with a (sub-)pixel box** (speed 500). Both must be covered by the eval grid.
- Scoring uses the **fresh** green and blue positions on the UI thread; it is not affected by the stale packet green (§5).
- When Total Counts resets (per path? per run?) ❓ pending L2.

## 4. TCP receive (commands) ✅

- One client at a time; listener/accept live in TX (§5). RX learns the connection through a notifier and enters `Receive`.
- Per RX iteration: `TCP Read(3, CRLF, 30 ms)` header → dispatch on byte 0 → `TCP Read(10, CRLF, 30 ms)` for 'P' or `(14, CRLF, 30 ms)` for 'C'; then the 5 ms Exit-notifier poll. **No command queue**; commands are applied one per iteration in arrival order; **≈ 5 ms floor per command (≤ ~190 cmd/s)**; excess commands back up in the OS socket buffer and are applied late.
- Byte order: `Type Cast` → **big-endian** ✅. CRLF read mode: a `0D 0A` byte pair *inside* a payload ends the read early → desync 🟡 (avoid commanding x or y = 3338 = 0x0D0A and similar; the client must dither around such values).
- 'P': x, y = i32; **clamped** (In Range and Coerce; lower inclusive, upper exclusive 🟡) to the clamp box (§1) and **always written** to `Boolean 2.Position` (top-left). Out of box → clamped position applied, dot turns red, message. ✅
- 'C': speed = **i32** (manual says u32), size = f64; clamped to [100,500] / [10,100]; **always written** to the sliders via Value(Signaling) → triggers the UI Value-Change events (path/size recomputation per L2 trace). ✅
- Bad header byte → `TCP Read(2000, Immediate, 30 ms)` flush + message; payload read errors are **unwired** (a partial payload is Type-Cast as-is → garbage/zero position applied) 🟡.
- **Idle timeout (error 56) every 30 ms with no header**: executes `Boolean 2.Left/Top ← TypeCast(partial header)` (likely (0,0) for an empty string ❓) and logs an error. Wiring ✅, effect ❓ → **the client must send a command at least every ~25 ms** (sim: option `idle_jump_to_origin`).
- Peer close / other error → `Wait`; reconnection is driven by TX accepting a new client.

## 5. TCP transmit (observations) ✅

- Listener on `TCP port` (default 6102, 500 ms create timeout); accept polled every 100 ms; sends only while a client is connected. Write error 62/66 → re-accept; 56 → retry.
- Packet (20 B, big-endian): `i32 gx | i32 gy | i32 dX | i32 dY | u8 eX | u8 eY | 0D 0A` where
  `gx, gy` = **stale green snapshot** (see below), `dX = |gx − bx|`, `dY = |by − gy|` (🟡 Absolute Value; **not** the blue position as the manual says), `eX, eY` = the FP `Error` cluster (fresh, written every UI tick) — element order (X, Y) 🟡.
- Send period: TCP Write + `Wait(ms)` **1 or 3 ms** 🟡 + 5 ms Exit-notifier poll → **≈ 6–8 ms (125–165 Hz)** ✅ structure.
- Green snapshot: refreshed only when `TickCount − last ≥ 30 000 µs` 🟡(units), and the packet carries the **previous** snapshot → **reported green is 30–76 ms old** (≈ 5–15 UI ticks) while the flags are fresh. ✅ structure.

## 6. Timing summary for the simulator

| Clock | Period | Tag | Sim range |
|---|---|---|---|
| UI tick (green step + scoring) | 5 ms timeout + case body | 🟡 | 5–9 ms, jitter ≤ 1 ms |
| TX packet | 6–8 ms | 🟡 | 5–10 ms |
| TX green snapshot refresh | 30 ms + 1 iteration; packet 1 snapshot behind | ✅/🟡 | 30–40 ms refresh, lag 1 snapshot |
| RX command apply | one per iteration, ≥ 5 ms, blocking reads ≤ 30 ms | ✅ | 5–8 ms floor |
| RX idle | 30 ms → possible jump to (0,0) | ❓ | option on/off |
| Windows UI thread stalls | — | ❓ | spikes 10–60 ms, p ≤ 0.5 % |

## 7. Windows sysid list (❓/🟡 to confirm)
1. UI tick period and jitter (from Error-flag transitions / green step timing after the stale offset is removed).
2. Packet period; snapshot refresh period; confirm bytes 8–15 are |diff| (send a known P and compare).
3. `>` vs `≥` in scoring; T formula (sweep Size and Speed, hold blue at known offsets).
4. Green Button Size vs Object Size %; pane content size on the test machine.
5. Idle 30 ms behaviour (stop sending for 100 ms, watch blue).
6. Partial-frame behaviour and the 0x0D0A-in-payload desync.
7. Path: N samples per path?, junction behaviour, Total Counts reset, Forward/backward traversal.
