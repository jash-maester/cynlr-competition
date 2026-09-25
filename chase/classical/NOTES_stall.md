# NOTES — stall-aware timing: `StallDetector`, `lead_sa`, `jpf_sa` (2026-09-26)

`stall.py`, registry `lead_sa`/`jpf_sa`, `scripts/validate_stall.py`, `tests/classical/test_stall.py`, SAC `stall_diag`.
**Mechanism (verified in the twin).** A stall delays one UI tick: green *and scoring* freeze, TX keeps sending the
same snapshot, then the green continues on the same path L ms late. Nothing is scored during the stall; the damage
comes after: (i) lead overshoots by v·L until a snapshot shows the freeze 39–78 ms later — with L ≤ 60 ms the stall
is over before it is visible, so holding cannot help (lead re-anchored with the twin's exact stalls: 2.54 → 2.54 %,
dev); (ii) jpf's junction clock, p0 fit and window slip by the sum of the path's stalls.

**Detector** (packets only): step fit of the cumulative arc length on stall-free time (5 samples before, 4 after,
quadratic); knobs L̂ > 8 ms, z > 3.5 (dev-tuned). Validation vs twin truth, 3 × 60 s, N = 200 (`…/stall_detector.json`):

| profile | recall (v ≥ 0.3 px/ms) | precision | L̂ − L ms | per-path stall sum sd: true → residual |
|---|---|---|---|---|
| s_nominal | 0.50 (0.52) | 0.42 | −2 ± 7 | 23 → 26 |
| s_relaxed | 0.60 (0.69) | 0.71 | −5 ± 7 | 52 → 35 |
| s_heavy | 0.65 (0.73) | 0.85 | −3 ± 10 | 57 → 41 |
| s_extreme | 0.60 (0.63) | 0.92 | −9 ± 9 | 172 → 133 (sum biased −45 %) |
| realistic | 0.54 (0.61) | 0.52 | −3 ± 11 | 41 → 40 |

Limits: slow motion is sub-pixel; straddled stalls are under-measured (a two-step model: 4× false positives, off);
N = 100 recall 0.3–0.5; `active` (frozen > 1.35 R̂) catches 90 % of stalls > 60 ms, none of the 10–60 ms ones.

**Parts** (dev, s_relaxed (200, 50), 24 paths, z 3.0; jpf 2.16 %): jpf_sa 1.21; without clock shift 1.41, fit
shift 1.43, window shift 1.62, all three 1.85; defer: no effect. Lead re-anchoring alone is harmful (2.54 → 4.58:
decelerations read as stalls), so `lead_sa` = lead + hold; inside jpf_sa the base re-anchors once at a time and
undoes it when the next sample fits the un-shifted history better (66/71 undone at (100, 10) nominal).

**Evaluation** (`reports/results/autoresearch/stall_aware.md`; 64 paths, seeds 100000+; Error % (pass %);
Δ = paired jpf_sa − jpf [95 % CI]; oracle 0.00 everywhere):

| profile | (200, 50) jpf → jpf_sa, Δ | (300, 25) jpf → jpf_sa, Δ | (100, 10) jpf → jpf_sa, Δ | lead → lead_sa (200, 50) |
|---|---|---|---|---|
| s_nominal | 0.96 (61) → **0.79** (66), −0.17 [−0.38, +0.03] | 1.22 → **0.64**, −0.58 [−0.87, −0.30] | 9.05 → 10.66, **+1.61** [+0.68, +2.50] | 1.85 → 1.84 |
| s_relaxed | 2.35 (30) → **1.65** (42), −0.70 [−1.07, −0.33] | 1.68 → **1.20**, −0.48 [−0.84, −0.14] | 10.67 → 11.74, **+1.07** [+0.08, +2.00] | 2.53 → 2.47 |
| s_heavy | 2.63 (17) → **2.00** (38), −0.62 [−1.11, −0.17] | 2.33 → **1.51**, −0.82 [−1.21, −0.48] | 12.33 → 13.11, +0.79 [−0.36, +1.85] | 2.65 → 2.56 |
| s_extreme | 5.46 → 5.48, +0.02 [−0.86, +0.87] | 5.18 → 4.87, −0.31 [−0.74, +0.13] | 14.01 → 17.37, **+3.36** [+1.33, +5.37] | 5.48 → **4.24** |
| realistic | 2.24 (28) → 2.46 (23), +0.22 [−0.34, +0.76] | 1.10 → **0.78**, −0.32 [−0.57, −0.10] | 12.41 → 13.77, **+1.36** [+0.07, +2.71] | 3.26 → 3.20 |

No stalls (dev, s_none (200, 50)): jpf 0.58 → 0.77. The (knob-free) undo rule was added after a first eval pass
showed the (100, 10) regression (+2.6 pp at s_nominal); it was checked on dev seeds only.

**Verdict.** At N ≥ 200 jpf_sa recovers a real share of jpf's stall loss — (200, 50) −0.6…−0.7 pp at relaxed/heavy
(≈ 1/3 of the 1.9–2.2 pp lost to stalls), (300, 25) −0.3…−0.8 pp at every level (65–80 % of the loss) — but it is
not a general win: (100, 10) gets worse everywhere (+0.8…+3.4 pp: re-anchor false positives, stall/junction
confusion on short, kinked paths), s_extreme is flat at (200, 50) (overlapping 40–100 ms stalls, sums
under-measured), the noisy `realistic` (200, 50) is +0.2 (n.s.), and no-stall costs ~0.2 pp. `lead_sa` ≈ lead except
s_extreme (−0.6…−1.2 pp: hold matters once stalls outlast a refresh). Use `jpf_sa` for N ≥ 200, `jpf` at N = 100.
**SAC features**: plumbing ready and tested (`stall_diag: true` + `base: jpf_sa`; zeros, validity 0 elsewhere),
but the signal is weak (recall 0.5–0.65, `active` blind below 60 ms) — the measured gain lives in jpf_sa's clock.
