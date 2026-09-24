# NOTES — SIM-2 path.py / SIM-3 bounds.py

Tags: ✅ confirmed from the extracted VIs / wiring · 🟡 inferred · ❓ unresolved (→ randomise in the sim, Windows sysid).

## What was confirmed about NI's `1D B-Spline Fit.vi` (source: the VI itself, dumped with pylabview)
NI's web help is a JS-only site (fetches returned the page shell; archive.org is blocked here), so the evidence
comes from the app's own copies of `1D B-Spline Fit.vi` and `B-Spline Fit_nD.vi` (LabVIEW 23.0, `NI_AALPro.lvlib`):
- ✅ `parameter selection` ring items, in order: 0 `"equally spaced"`, 1 `"chord length"`, 2 `"centripetal"`.
  The app wires 2 → centripetal (matches `re/traces/L2.md`).
- ✅ Default data (DFDS): `degree` = 3, `# of control points` = 10, `parameter selection` = 2. The app leaves the
  control-point count unwired → **10 control points** (upgrades SPEC's 🟡 to ✅ for the default value).
- ✅ The 1D wrapper stacks (X, Y) into a 2-column array and calls `B-Spline Fit_nD.vi` with an *empty* `parameter`
  array → parameters are computed inside the core from the ring selection. Outputs `Best B-Spline Fit X/Y` have
  the input length (least-squares curve evaluated at the data parameters); `residue` is a DBL.
- ❓ The nD core is a single Call Library node into `lvanlys.dll` (`BSplineFit_head`): knot placement, endpoint
  handling and the exact residue definition are not readable from G. A web snippet of NI's help says the method
  "computes the interim knot vector", which hints that the selection also drives the knots — unconfirmed.

## Implementation choices (chase/sim/path.py)
- Parameters: centripetal ū_i ∝ Σ √|ΔP| normalised to [0, 1] (chord / uniform available). Knot vector: clamped,
  **uniform interior knots** by default (`knots="uniform"`, 6 interior knots at j/7); Piegl–Tiller averaging
  (`knots="average"`) exposed. On `aaa` (n=300) the two differ by max 18.8 px / mean 8.2 px 🟡.
- Least squares via normal equations on the (M×10) design matrix (`scipy.interpolate.BSpline.design_matrix`),
  lstsq fallback. `generate_path(n=500)` ≈ 0.23 ms, n=100 ≈ 0.10 ms (M2-class laptop).
- ❓ **Endpoints**: a plain LS fit does *not* interpolate the first/last seed: over 500 random paths the endpoint
  deviation is mean 16.5 px, max 46 px (aaa: 24.7 / 21.4 px; bbb: 9.4 / 3.1 px). Because the next path's first
  seed is `Last Position` (the last *drawn* point), this would be a visible junction **jump** of that size in the
  app if NI's fit is unconstrained. Piegl–Tiller's global approximation (A9.7) instead pins the end control
  points to the data ends. Both are implemented (`PathParams.fix_ends`, default False = plain LS, since NI exposes
  a `Weight` input which would be redundant with pinned ends); SIM-5 should randomise it and Windows sysid should
  measure the green jump at junctions.
- 🟡 **Joint pause**: the ramp duplicates the joint points, so consecutive parameters are equal and the fit emits
  two identical points at indices n-1/n and 2n-1/2n → the green stays put for one tick at each interior joint
  (observable in packet streams: a repeated green position mid-path, not at a junction).
- Seeds: `[last] + 3 × round_half_even(inset + U[0,1)·(pane − 2·inset))` ✅. Ramp: `start + k·(end−start)/(n−1)` ✅.
  `clip_to_box` = In Range and Coerce: NI always coerces to the *exact* limit regardless of the include flags
  (they only affect the unwired `In Range?` output) → values ≥ R become R ✅ (NI help + forum threads).
- `load_seed_file` verified: aaa = (0,0),(1479,349),(633,1116),(1093,201); bbb = (1100,189),(1031,112),(309,473),(937,652).

## bounds.py
Direct transcription of SPEC §3 with I32 adds and DBL halving like the app; strict/non-strict via a flag; the
SPEC tolerance table (2T = 45.6 … 0.8 px) is asserted in the tests. `green_size` uses 0.56·Size% with
round-half-even (I32 Button Size). `PathScore.tick(err, active=None)` keeps the interface's one-argument form.

## Plots (scripts/render_paths.py → reports/figures/paths_{aaa,bbb,random,knots_compare}.png)
- `paths_aaa.png` (n=100 | 500): smooth cubic through the four seeds; the sharp cusp at s1 (1479,349) is rounded
  off by ≈100 px (the curve peaks at x≈1380), the s2 cusp by ≈40 px; the curve starts at (−24, 6) instead of
  (0,0) and ends 21 px short of s3. rms(fit − polyline) ≈ 31 px. n only changes the sample density (max step
  20.9 px at n=100, 4.4 px at n=500), not the shape — as expected for a parametric LS fit.
- `paths_bbb.png`: a gentler path (seeds close together); rms 9 px, endpoint deviations 9.4 / 3.1 px, the s2 turn
  is rounded by ≈25 px. Both match the manual's "Paths Traced" description (smooth curves through the seed points,
  corners rounded); the manual's x range starting at −100 is consistent with curves overshooting the pane origin.
- `paths_random.png`: four consecutive Testing-mode paths from (0,0) at n=200; each starts where the previous
  ended (position continuous, velocity not); curves bulge outside the polyline at sharp turns.
- `paths_knots_compare.png`: uniform vs averaged knots on aaa — same shape, ≤ 19 px apart, largest near the cusps.

## Deviations from the brief
- Extra kwargs on `PathParams`/`bspline_fit` (`knots`, `fix_ends`) and helpers `generate_path_full`,
  `path_from_seeds`, `parameterise`, `knot_vector`, `GeneratedPath`; the INTERFACES signatures are unchanged.
- `tests/sim/__init__.py` added (empty) so `tests/sim/test_path.py` does not collide with other test modules.
- No `re/tools/bspline_ref.py`: the VI dumps live in the scratchpad and the findings are recorded above.
