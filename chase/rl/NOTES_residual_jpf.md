# NOTES — residual SAC on `jpf` (2026-09-25)

`configs/sac_residual_jpf.yaml`, tests `tests/rl/test_residual_jpf.py` (8). Launch: 3 × 1M steps, B = 16: seeds 0
and 1, plus a lead control with the same randomisation, features and guard (`--base lead`).

**Observation (+44 → obs 154 = 56 + 48 residual extras + 32 + 12 + 6 delay).** Both blocks go after the existing
ones, so older configs keep their layout (`chase/rl/features.py`).
- `flag_blue: 8`: the last 8 packets' `(ex, ey, (scored blue − base command)/2T)`, clipped at ±5. The scored blue
  is the newest of the obs builder's last 6 commands with `|g − cmd| == |diff|` on both axes. It matches 99.6 % of
  packets; otherwise the previous blue is kept.
- `jpf_diag` (`JPF_FEATURE_NAMES`, 12 values): in_window, ticks_to_end/100 plus a validity bit (NaN when the clock
  cannot predict), p0 − green /2T, target − p0 /2T, P(in), sd/2T, n_snap/10, n_flag/50, σ_t in ticks/10.
  NaN is set to 0 and values are clipped at ±10. On a lead base the whole block is 0.
- `command_first`: the base command (memoised) is computed before any diagnostic is read, so the diagnostics
  describe the command about to be sent. `install_diag_cache` memoises `bank.diagnostics` per
  (reset, n_observe, n_command). It also swaps out jpf's growing `cmd_ms` lists during the call: their medians
  cost ~0.3 ms per env at 10k commands. The two `*_cmd_ms_p50` monitoring keys read NaN through the cache.

**Reward.** `shaping_in_window: false` sets `RewardAligner.lam_scale` to 0 for the ticks up to the next slot when
the base reports `jpf_in_window` at this step's send (proxy: that step's term); `−1[flag]` stays. Default true =
unchanged (85 rl/envs tests pass).

**Aligned + n-step = 3 composes correctly.** `AlignedCollector` (batched) pushes each env's transitions in step
order, so every per-env window is (s_t, a_t, r_t + γ r_{t+1} + γ² r_{t+2}, s_{t+3}). The smoke test checks that
every stored disc is γ³. The one bug was at a periodic reset or stage switch: pending windows crossed from the old
stream into the new one. `ChaseTrainer._new_collector` now drops them, losing ≤ 2 transitions per env.

**Randomisation** (`ResetRandomiser`, residual.py, instance hooks only). At every reset (every 10k slots per
env), each env draws a (speed, size) pair from {(200,50) .4, (100,10) .3, (300,25) .3} and a profile from
{nominal .6, harsh .3, vm .1}. Draws are systematic (expected counts = B·w), seeded from the reset seed. The
randomiser sets per-env arrays because `_choose` samples speed and size independently. Other profiles re-reset
their envs with `twin.profile` swapped. Nominal-only below 15 % of `total_steps`; the eval env always mixes (same
draw per seed). Every env uses the nominal-tuned base (a client does not know its profile).

**Throughput** (3 parallel runs, UTD 0.5, 2 threads, B = 16). 3k-step runs: jpf 198 and lead 305 steps/s; the
env alone runs at 3.3k/s. Live: warm-start 215 steps/s, then jpf 155 and lead 167. `wall_budget_s: 6300` stops
the loop at about 0.9M steps; the final evals follow, and each run ends in about 6.6 ks.

**Caveats.** Lead has no window, so the control differs in base and in-window shaping (never on), not in
features, guard or randomisation. Periodic eval = 32 mixed paths (noisy): judge with `scripts/evaluate.py`.
