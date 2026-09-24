# REVIEW (task RE-R) — independent re-derivation of SPEC.md claims from MP_BDHb.xml / MP_FPHb.xml

Method: `looptrace.py` dumps of eventStruct[217], whileLoop[169]/[2200]/[2370], plus `re/tools/scratch_review_cn.py`
(disable-structure internals, compound-arithmetic flags) and `scratch_review_fp.py` (FP geometry, cluster field order).
Terminal convention verified on three independent anchors (Divide (56,56)/2.0 → p2/p1; In Range and Coerce lo=Left→p2,
hi=Right→p4; Select t/s/f = p3/p2/p1): parmIndex counts bottom-up, so binary ops are `p2 ∘ p1` and comparisons are `p2 ? p1`.
Event-frame identities from `EventNodeEvents`: frame 0 = source 4 "[0] Timeout"; frames 5/6/7/8 = Value Change (type …826) of
Object Size (ddo 5) / Auto? (8057) / Load (8842) / Save (9401); frame 3 = Object Speed (4097) with type …832 (NOT Value Change).

| # | Claim | Verdict |
|---|---|---|
| 1 | Scoring in the 5 ms timeout case; T = (0.1·Size + 56·(1−(Speed−100)/400))/2.5; D = \|(Pg+Sg)/2 − (Pb+Sb)/2\| | **CONFIRMED** (algebra), with two corrections: Sb = **20** not 24; Error % denominator is the `++` tick counter, not `Total Counts`; `>` vs `≥` UNDECIDABLE |
| 2 | TX bytes 8–15 = \|gx−bx\|, \|by−gy\|; green = snapshot refreshed when Tick−last ≥ 30000; packet carries previous snapshot | **CONFIRMED** (prim#37 = Absolute Value remains 🟡: unlabeled 1-in/1-out; µs units 🟡 from label only) |
| 3 | RX 'P': 10 B CRLF 30 ms; x,y In-Range-and-Coerced to content rect ∓28; clamped value always written; error 56 → Left/Top ← TypeCast(header) | **CONFIRMED** |
| 4 | Green Button Size from Object Size % | **CONFIRMED formula found**: Button Size = (56,56)·(0.01·Size%) per axis, written at init and on every Size Value Change |
| 5 | Speed semantics / new-path trigger / first seed = Last Position | **CONTRADICTED in part**: Speed = samples **per segment** (3 segments → ≈3·Speed samples per path), not per path; new path at index end (only when not Auto?) or on Speed/Load events; first seed = Last Position CONFIRMED |

## 1. Scoring (eventStruct[217] frame 0 diag[225], timeout CONST[280] = 5 ms; select[6516] "False" frame diag[6536])
Threshold chain (all in the False frame, evaluated every tick from the LIVE slider values via propNode[18663] Speed.Value and
propNode[18732] Size.Value):
- prim#104[18686]: p2 = Speed(u32), p1 = CONST[18594] 100 → `Speed − 100` (u32 arithmetic; slider min 100 so no wrap)
- prim#106[18697]: p2 = that, p1 = CONST[18606] 400 → `(Speed−100)/400` (DBL out)
- prim#104[18710]: p2 = CONST[18618] 1.0, p1 = quotient → `1 − (Speed−100)/400`
- prim#105[18721]: p1 = that scalar, p2 = CONST[18526] (56,56) → cluster `56·(1 − (Speed−100)/400)` per axis
- prim#105[18757]: p1 = CONST[18630] 0.1, p2 = Size% → `0.1·Size`
- prim#103[18769]: p1 = 0.1·Size (scalar), p2 = cluster → `0.1·Size + 56·(1 − (Speed−100)/400)` per axis
- prim#106[18784]: p2 = cluster, p1 = CONST[18653] 2.5 → **T = (0.1·Size + 56·(1 − (Speed−100)/400)) / 2.5** → FP "Cluster" and prim#113 p1.
  The constants 2.0 / 0.01 / 100.0 in this frame are NOT in the T chain: 2.0 ×2 (CONST[19383], [17281]) are the (P+S)/2 divisors,
  0.01 (CONST[14684]) is the 1 % red-text threshold, 100.0 (CONST[14524]) scales Error % for display.
Distance: prim#103[19353] Pb+Sb (propNode[19310] Boolean 2 Position, Button Size) → /2.0 [19364]; prim#103[17241] Pg+Sg (nMux[8516]
freshly clamped green position + propNode[4716] Boolean.Button Size) → /2.0 [17270]; prim#104[15489] p2 = green half, p1 = blue half →
prim#37[17657] → D (cluster) → FP "Error Graph", "Cluster 2". Compare prim#113[14363]: p2 = D, p1 = T → `D ? T` (true = out of
tolerance) → FP "Error" (cluster of 2 unlabeled Booleans, field 0 = Left/Width axis) and prim#162 → prim#212[480] Or → "Position Error".
Strictness: prim#110 and prim#113 are different ids and both are "exceed"-type comparisons (110 drives "ratio > 1 % → red"), so exactly
one of them is strict; which one is UNDECIDABLE from the heap (no primitive-name table in pylabview).
**Correction — Sb**: UI init frame writes `propNode[13858] Boolean 2.Button Size ← CONST[15314] (20,20)`, and the FP part
bigMultiCosm of Boolean 2 is 20×20 inside 24×24 bounds. The scoring reads Button Size, so **Sb = 20, not 24** → Pb* = Pg + Sg − 20.
**Counters**: in the False frame every tick does `++ ← Increment(++)` (prim#34[6996]), `Err_cnt += BoolTo01(eX∨eY)` (prim#69[3148],
prim#103[2718]) and `Error % = 100·Err_cnt/++` (prim#106[3792] p2 = Err_cnt, p1 = `++`; prim#105[59]). `Total Counts` (DBL) is a
different state field (= number of path samples, set in graph_compute) and is used only for the end-of-path test. Both `++` and
`Err_cnt` are reset to 0 (CONST[22249] → nMux[301]) in the "True" (end-of-path) frame — i.e. at every path end / direction reversal —
and are NOT reset by graph_compute, Speed or Size events.

## 2. TX packet (whileLoop[2200] frame "TCP_Send" diag[4150])
- prim#104[10942]: p2 = Position 2.Left (nMux[8563] ← nMux[12089] ← selTun[2736] loop-entry state), p1 = Boolean 2.Position.Left
  (propNode[13634]) → prim#37[7455]; prim#104[11128]: p2 = Boolean 2.Top, p1 = Position 2.Top → prim#37[11273]. Type Cast [114]/[9836]
  → concat[5897] → concat[3741] slot 2. So bytes 8–15 = f(gx−bx), f(by−gy) with f = prim#37 (Absolute Value 🟡; primResID 1054 sits
  between Divide 1053 and the next arithmetic id, and the same prim feeds a positive-threshold compare in scoring). Not the blue position.
- Packet order = concat[3741] term order: [Pos2.L,Pos2.T] | [f(dx),f(dy)] | TypeCast(Error[0]) | TypeCast(Error[1]) | '\r' | '\n' = 20 B.
- Snapshot: prim#104[10911] p2 = subVI "Tick Count" (label "Tick Count(uSec)"), p1 = state time_diff(us) → prim#113[10302] p2 vs
  p1 = CONST[10711] 30000 → select[9016] "True": time_diff ← Tick Count2, **Position 2 ← old Position (nMux[10661])**, Position ←
  Boolean.Position, Bounds ← Boolean.Bounds (propNode[4125]). The packet reads Position 2 from the entry state → one snapshot behind.
  Units: only the subVI output label says µs; the subVI is not in the extracted set → 🟡 (30 ms if µs).
- Wait after a good write: prim#110[5868] p2 = bytes written, p1 = String Length → Select 3 ms (t) / 1 ms (f) → 1 or 3 ms depending on
  the unresolved strictness of prim#110 (equal counts → `>` gives 1 ms, `≥` gives 3 ms).

## 3. RX 'P' and idle (whileLoop[2370] "Receive" diag[4624])
- Header prim#317[2713]: 3 B, CRLF, 30 ms; its error out → select[3262] (frames OTHER / 56 / 66,Default); its data out → selTun[3996].
- 'P' frame diag[19269]: prim#317[5579] 10 B, CRLF (CONST[12914]=2), 30 ms (CONST[12931]); x = TypeCast(String Subset offset 0
  (unwired) len 4) [532]/[1195], y = TypeCast(offset 4, len 4) [4377]/[4608], both I32 big-endian.
  prim#118[10552]: lo = Bounding Box.Left, x, hi = .Right; prim#118[10833]: lo = .Top, hi = .Bottom; coerced outputs (p1) → mux[4925]
  → propNode[13518] Boolean 2.Position with no enclosing case → **always written**. In-range flags only drive Colors[4]/message via
  prim#95[9966]. Bounding Box (init diag[4232]): Pane 2.ContentBnds ± (56,56)/2.0 → Left+28, Top+28, Right−28, Bottom−28
  (prim#103[12928]/[12955], prim#104[12967]/[12993] p2−p1), computed once. Inclusivity of the limits is not in the prim XML → UNDECIDABLE
  (affects only the flag, not the clamped value).
- Frame "56" diag[9375]: propNode[1043] Boolean 2.Left ← TypeCast(selTun[3996][0:4]), .Top ← TypeCast([4:8]) (prim#160[8639]/[9154]),
  where selTun[3996] is the header read's data out (whatever partial bytes arrived). Confirmed.

## 4. Green Button Size
- Init diag[4656]: prim#105[3460] 0.01 (CONST[3512]) × FP "Object Size (%)" → prim#105[3447] × CONST[3527] (56,56) → propNode[1774]
  Boolean.Button Size; the same value is stored in the state field "Button Size" (nMux[5982]).
- Frame 5 (Object Size Value Change) diag[339]: prim#105[1875] 0.01 (CONST[1913]) × NewVal → prim#105[1728] × CONST[835] (56,56) →
  propNode[1081] Boolean.Button Size. **Sg = 56·Size%/100 per axis** (DBL cluster coerced to the integer property: 10 % → 5.6 → 6,
  50 % → 28, 100 % → 56). The FP design size (bounds 36×36, button part 28×28) is overwritten at init and is irrelevant.
- The 'C' command's Value(Signaling) write fires this Value Change, so size changes over TCP take effect immediately.

## 5. Speed semantics and path life cycle (frame "graph_compute" diag[315]; timeout True frame diag[6542])
- Seeds (select[11683] "False" diag[11719]): aBuild[8969] = [Last Position] then forLoop[7505] N = 3 random points
  Left + rand·Width, Top + rand·Height (state "Bounds": Width/Height = Right−Left−56 / Bottom−Top−56 by cpdArith[5717]/[5289] invert
  flags 🟡) → 4 seeds, **first = Last Position** (= the last clamped green position written by the timeout case, nMux[12000]). Confirmed.
- forLoop[8073] runs nSeeds−1 = 3 times: `Ramp Pattern by Samples.vi` (subVI[15007] for Left, [13766] for Top) with start = seed[i],
  end = seed[i+1], **samples = state "Object Speed"** (lpTun[8318] ← nMux[10703]); the ramps are concatenated (aBuild[8532]/[12844]).
  → Speed is the **sample count per linear segment**, not a step size or a period; the path holds 3·Speed samples.
- commentNode[15298] is a Diagram Disable Structure with activeDiag = 1 (calibrated on commentNode[6499], whose activeDiag = 1 is the
  near-empty frame while the dead whileLoop[16257] sits in frame 0). Enabled frame = `1D B-Spline Fit.vi` (X = ramp X, Y = ramp Y,
  degree 3, parameter selection 2) → "Best BSpline Fit X/Y" (same length as input). `Interpolate 1D.vi` is in the DISABLED frame.
- prim#139[8871] size → prim#35[9282] (Decrement) = 3·Speed−1 → `Total Counts` (DBL) and Array Subset from index 1, length N−1 for both
  axes → "Generated Points" {xi used, yi} (drops sample 0). State: Timer ← 1, Forward ← True, Incrementer ← 1, State ← event.
- Timeout tick: green ← clamp(xi used[Timer], yi[Timer]) into Ball_Bounds (prim#118[5500]/[2512]); Timer ← Forward ? Timer+1 : Timer−1
  (prim#136[11606], [14136], [14045]). End test at the frame head: prim#96 (Or 🟡) of cpdArith[9638] = (Timer ?≥ ToI32(Total Counts)−1
  [prim#41→prim#35→prim#110[12710]]) ∧ Forward and cpdArith[9551] = ¬Forward ∧ (Timer==0 🟡 prim uid 1736). So a path lasts ≈ 3·Speed−2
  ticks (Speed 100: ≈300 ticks ≈ 1.5–2.4 s; Speed 500: ≈1500 ticks).
- End-of-path "True" frame: reset ++/Err_cnt; then if `Auto? ∧ (ArraySize(xi used) ?0)` → Forward ← ¬Forward (reverse on the same path,
  no regeneration; graph_compute would also keep the stored seeds via select[11683] "True"); else State ← graph_compute → new path.
  prim#3 is most consistently "Greater Than 0?" (the same prim gates "Load enabled iff Auto? ∧ files exist" in frames 6/8), so with
  Auto? = TRUE the dot ping-pongs on a fixed path and with Auto? = FALSE a new random path starts at every end. Auto? default: not in FPHb.
- Other triggers of graph_compute: frame 3 (Speed slider, stores CtlRef.Value into state "Object Speed", Incrementer ← 1) and Load.

## Additional discrepancies vs SPEC.md
1. §1/§3: blue Button Size is **20×20** (init CONST[15314]; FP button part 20×20 in 24×24 bounds), not 24 → Pb* = Pg + Sg − 20.
2. §3: "Error % = 100·Err_cnt/Total Counts" → denominator is the `++` tick counter; `Total Counts` = path sample count (3·Speed−1).
3. §2: "N = Speed samples per path" → Speed = samples per segment; ≈3·Speed−2 ticks per path. `Interpolate 1D.vi` (method 3, ntimes 1)
   is inside the disabled frame and never runs; only `1D B-Spline Fit.vi` (degree 3, parameter selection 2) is live.
4. §4 'C': the Speed slider's event frame 3 has event type code …832, unlike the Value Change frames (…826). A `Value(Signaling)` write
   from RX only fires Value Change, so a TCP 'C' speed change updates T immediately (live Value read in the timeout case) but very likely
   does NOT regenerate the path nor update the state "Object Speed" used by graph_compute (🟡 — code 832 is probably Mouse Up).
   'C' size changes do fire frame 5 and resize the green immediately.
5. §0: the UI loop has no 5 ms Exit-notifier poll (stop comes from the case's "status" tunnel, lTst[188]); its tick is purely the
   Event Structure timeout + case body. RX/TX do have the 5 ms poll.
6. §2: ++/Err_cnt are reset at every path end and reversal, but not when a Speed/Load event forces graph_compute mid-path.
7. §1: pane resize (frame 4) recomputes Ball_Bounds from the state "Button Size" (= 56·Size %/100, set only at init), not (56,56);
   RX's Bounding Box is never recomputed. FP pane part rect is 1489×1142 inside 1506×1159 bounds (17-px scrollbar strips) → the
   content rect on Windows may be 1489×1142 rather than 1506×1159.
8. §2 "Random seeds scaled by Pane 2 bounds": the multipliers are state "Bounds" = (Right−Left−56, Bottom−Top−56) 🟡 (cpdArith flags).

## Summary
- Claim 1 CONFIRMED for the T formula and the (P+S)/2 distance; the constant chain order is exactly as in SPEC §3. Two corrections:
  Sb = 20 (init writes (20,20)) and the Error % denominator is the per-path tick counter `++`; strictness of the compare stays open.
- Claim 2 CONFIRMED: bytes 8–15 are prim#37(gx−bx), prim#37(by−gy) (Absolute Value 🟡); the packet uses Position 2 = the snapshot
  before the last refresh; refresh gate is Tick−last vs 30000 with µs known only from a subVI label.
- Claim 3 CONFIRMED in every detail (10 B CRLF 30 ms; ContentBnds ∓28 computed once; coerced value always written; 56 → header Type Cast).
- Claim 4: Button Size = (56,56)·0.01·Size % at init and on each Size Value Change (nodes 1774/3447/3460 and 1081/1728/1875).
- Claim 5 CONTRADICTED on the count: Speed is samples per segment (3 segments), path ≈ 3·Speed−2 ticks; only the B-spline fit is
  live; new path at index end unless Auto? (then direction reversal); first seed = Last Position confirmed.
- Most consequential for the simulator: Sb = 20, path length ×3, and the likelihood that TCP 'C' speed changes do not regenerate the path.
