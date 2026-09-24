# NOTES — chase/envs (SIM-5 env layer: ChaseEnv, obs, reward alignment, collectors, policies)

## What is where
- `backends/sim.py` `RecordingTwin(VecTwin)` wraps `_ui_tick/_rx_step/_tx_step/_pq_push/next_packet` to record one record
  per **scored UI tick** (env, active 'P' seq, path_id, ticks, flag, true centre dx/dy), the global tick at which every
  'P' was applied and the snapshot tick of every packet; `chase/sim/*` untouched. `SimBackend` = reset / next_packet /
  send_position / send_config / client_delay_us / drain (+ read-only ground truth).
- `obs.py` `ObsBuilder` (56 features, `feature_names()`) · `chase_env.py` `ChaseEnv`, `EnvConfig` (`configs/env_default.yaml`)
  · `reward.py` aligner/path stats/proxy · `collector.py` · `policies.py` · `scripts/eval_policy.py` (`--table` = table below).

## Design as built (deviations from the task text in bold)
- One step = one packet; exactly one 'P' per step at `t_send = t_arrival + client_delay_us()` (profile draw, no sleeps).
  `truncated` = path_id changed since the previous step, `terminated` = False, never resets mid-stream. `reset(seed)`
  rebuilds the twin (seed None → previous + 1, reproducible) and sends the client's 'C'.
- Credit alignment uses **recorded per-tick truth** (no reconstruction): reward of command k = mean over ticks whose active
  seq is k (a tick at exactly t_apply is scored before it: UI < RX tie rule); final once a later 'P' is applied, i.e.
  **1–2 steps after sending** (client→apply < 1 ms; the 8–14 ticks are snapshot age: `info["d_true_ticks"]` = apply tick −
  snapshot tick of the packet the command used, median 11). Zero-tick commands (superseded before a tick, or dropped)
  inherit the next scored command's reward with `n_ticks = 0` as the never_active flag (0.16 % ideal, 0.8 % nominal).
- Proxy reward: `-1[ex|ey] - lam·((|f8|-|Sg-20|)² + (|f9|-|Sg-20|)²)/(2T)²` — **the known top-left offset of a perfect
  blue is removed** (otherwise the term is a constant ≈ 2 at size 100 / speed 500).
- Distinct snapshots: a green change counts only if ≥ `min_isi_ms` (28) after the previous one (refresh ≥ 30 ms in every
  profile); faster changes are per-packet noise (`obs_noise_sigma`) — without this harsh/ood saw a "snapshot" per packet
  and v_ref collapsed. Junction rule: jump > 4·v_ref **or turn > 60° (cos < 0.5)** instead of a strict reversal (ideal
  (100,50): 45/72 boundaries caught vs 36/72, ≈ 3–4 % false positives from spline hairpins either way). A new path leaving
  in the old direction is invisible from snapshots; the classical tier's N̂/phase goes through `extra_features`.
- Commands clipped to the spec pane box; CRLF dither is a wire concern (TcpBackend). `speed`/`size` may be lists →
  sampled per env at reset. Bytes 8–15 auto-detected per env with the TcpBackend vote rule.
- `AlignedCollector` (default `batched=True`) pushes one transition per env at a time in step order (ReplayBuffer needs a
  leading dim = n_envs and per-stream n-step windows) → buffer holds `B × min_b(finalised_b)`; `batched=False` pushes
  singles. `ProxyCollector` pushes every step. `done` is always 0.
- Oracle: `oracle_base(state)` = `twin.oracle_target` at the first tick strictly after `max(t_rx_free, t_send + net_median)`;
  exact via `action_mode="residual", base_fn=oracle_base` (a = 0), which `eval_policy.py --policy oracle` sets up.

## Eval (`scripts/eval_policy.py --table --paths 32 --n-envs 8`, seed 100000, per-path Error % = the app's metric)
| profile | speed | size | echo mean | echo p95 | echo pass | oracle mean | oracle p95 | oracle pass |
|---|---|---|---|---|---|---|---|---|
| ideal | 100 | 10 | 59.61 | 89.19 | 0 % | 0.00 | 0.00 | 100 % |
| ideal | 200 | 50 | 33.12 | 61.95 | 6 % | 0.00 | 0.00 | 100 % |
| ideal | 500 | 10 | 99.61 | 100.00 | 0 % | 13.69 | 18.22 | 0 % |
| nominal | 100 | 10 | 69.18 | 91.21 | 0 % | 0.00 | 0.00 | 100 % |
| nominal | 200 | 50 | 42.40 | 71.43 | 0 % | 0.00 | 0.00 | 100 % |
| nominal | 500 | 10 | 99.92 | 100.00 | 0 % | 15.72 | 22.19 | 0 % |
- Oracle = 0.00 % on the wide boxes in ideal **and** nominal (random delay handled by reading `t_rx_free`): the timing /
  credit chain is validated. At (500, 10) the box is ±0.8 px on a ~1 px/tick target and one 'P' per 6.5 ms packet cannot
  move the blue for every 5.5 ms tick (≈ 15 % of ticks are a command's second tick) → **oracle floor ≈ 14–16 %** with one
  command per packet; < 1 % there needs > 1 command per packet (RX floor ≤ 190 cmd/s) — a policy design item.
- Harsh: `rx_apply_floor` (5–8 ms) can exceed `tx_period` → commands back up (SPEC §4; ≈ 86 pending/env after 2000 steps): the `gate` action's job.
## Throughput (Apple M2, B = 32, echo, env steps/s): ideal 60k · nominal 37k · harsh 26k
Bare twin at B = 32 nominal: 88k (SIM-5's 1e5 is unmet at B = 32 even by the twin). Step profile: twin 50 %, obs 25 %, aligner 12 %.
