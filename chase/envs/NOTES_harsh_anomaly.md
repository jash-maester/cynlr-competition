# Harsh-profile oracle anomaly (2026-09-26)

**Symptom.** Env route, `harsh`, 300 x 25, seed `cell_seed(100000, 1)`, 5.5 ms clock: the oracle scored 0 % on most
paths but 15-62 % on ~15 % of them (mean 6.22 %). Every nominal-derived profile gave 0 %.

**Root cause: an env bug, not the sim.** `ChaseEnv.command_from_action` clipped every command to a *fixed* box built
from the spec's nominal pane (1520 x 1170 -> x <= 1492, y <= 1142). `harsh` / `ood` set `pane_random`, so the twin
draws the pane from 1200-1900 x 800-1200. On a wider pane the path goes past x = 1492, the app coerces green to its
own (larger) box, and the env pinned blue at 1492.
- Trace (EnvRecorder, path 29, 62.2 %): blue x = 1492 on every flagged tick while green x ran from 1755 down to 1698.
  Over all 64 paths, 3575 of 3575 flagged ticks had the target (green + Sg - Sb) beyond the env box. The twin pane in
  that realisation is >= 1784 wide.
- No idle jumps to (0, 0), backlog max 1, withheld 7.8 %. Hypotheses (1)-(3) and (5) do not explain it. It is (4):
  pane_random + clamp.
- Pins (oracle, 32 paths, same seed, pre-fix): harsh with `pane_random: false` -> 0.00 % on all paths. Harsh with
  idle jump, cmd/obs drops and dups, tcp regen, spikes and stalls all turned off but pane 1840 wide -> 7.90 %
  (9 paths bad). Nominal-derived sweep profiles never randomise the pane, which is why they were clean.
- The same clamp also sat on top of the classical controllers' commands in `env:<ctrl>`. The client route
  (`eval_grid.run_cell`) uses only the controller's own `PaneEstimate`, whose far edge grows with the observed green.
  That explains the ~2 pp env-vs-client gap under harsh (guard_*.md).

**Live impact.** `run_live.py` with a classical controller is **not** affected (it uses `PaneEstimate` / `PaneBox`).
`run_live.py --policy sac` (`chase/live/sac_policy.py`) had the same fixed `box_hi` from the bundle. On a real pane
wider than 1520 px, a SAC policy would have pinned blue at x = 1492 (1520 is only an "assumed" spec value), so this
can happen on a live client.

**Fix (implemented).** `ChaseEnv.clip_hi()` sets the far edge to max(nominal inset edge, running max of the observed
packet green, `obs_builder.gmax`). That is the client's own knowledge and the same rule as `PaneEstimate`.
`LiveSacPolicy.command` got the identical rule, so live stays bit-identical to the env (tests/live parity: 9 passed).
Nominal-pane behaviour is unchanged, because gmax <= 1492 there and nominal has no obs noise. Running trainers already
imported the old code. Only new processes see the change: harsh/ood-trained runs then get commands past 1492 on wide
panes. Considered and rejected: no far-side clip. The app coerces, but then a command outside the true box never
matches the shown blue, which breaks AckGuard acks.

**After the fix (reproduce cell, 64 paths).** Oracle mean **0.014 %**, max 0.8 % (path 28), 0.1 % on path 3, 0.0 %
on all others. Withheld 7.9 %, backlog max 1. `env:lead` on the same cell: 1.14 % (client route `lead`: 1.00 %).
What remains is the first excursion past the observed extremes: the clip lags the stale green. A live client pays
the same cost.

Regression test: `tests/envs/test_harsh_anomaly.py` (wide pane, oracle; before the fix blue could never exceed x = 1492).
