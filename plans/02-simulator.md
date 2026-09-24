# 02 — Simulator (Digital Twin) and Environment

## Goals
1. **Behave like the app:** same path generator, bounds, error metric and packet semantics as `re/SPEC.md`.
2. **Be fast:** vectorised NumPy, B parallel envs, well over 10⁵ steps/s on the MacBook CPU.
3. **Be robust:** every timing and noise parameter is randomised per episode over ranges that include the real
   Windows behaviour.
4. **Allow a direct swap:** the same agent code runs against the simulator, the local TCP stub server, and the
   real Windows app.

## Layers

```
 ┌──────────────────────────── chase.sim ─────────────────────────────┐
 │ path.py      seed sampler + B-spline + resample (exact per SPEC)    │
 │ bounds.py    Ball_Bounds(size), Error X/Y, Err_cnt / Error %        │
 │ timing.py    event-time model of L2 / L3 / L4 clocks + network +    │
 │              agent compute; produces the delay, duplicate/skip obs  │
 │ core.py      VecTwin: batched state, step(actions) → packets        │
 └───────────────┬───────────────────────────────┬────────────────────┘
                 │ in-process (fast)             │ over TCP (realistic)
        ┌────────▼─────────┐            ┌────────▼──────────────────────┐
        │ chase.envs       │            │ chase.sim.server              │
        │ SimBackend       │            │ asyncio TCP stub on :6102     │
        │ (vectorised)     │            │ speaks the exact 20/17/13 B   │
        └────────┬─────────┘            │ protocol → exercises the real │
                 │                      │ client/RealBackend on macOS   │
        ┌────────▼──────────────────────┴────────────┐
        │ ChaseEnv (Gymnasium API)                    │
        │  ObsBuilder · RewardFn · DelayEstimator     │
        │  backends: SimBackend | TcpBackend          │
        └─────────────────────────────────────────────┘
```

## Timing model and noise injection (the part that matters most)

The simulator runs in **continuous time** (event queue on a microsecond clock), not on a fixed global tick. Each of
the app's clocks is an independent event source with its own period, phase and jitter, and stochastic disturbances are
injected on top. Numbers follow `re/SPEC.md §8` / `configs/spec.yaml` (nominal → range):

| Source | What is injected | Nominal | Range (sampled per episode) |
|---|---|---|---|
| UI tick (green step + scoring) | period + Gaussian jitter per tick | 6.0 ms, σ 0.3 | 5–9 ms, σ 0–1 ms |
| **UI-thread stalls** | at each tick, with prob p the next tick is delayed by a stall of U[10, 60] ms (green freezes, scoring pauses, TX keeps sending stale data) | p = 0.1 %, 10–40 ms | p 0–0.5 %, 10–60 ms |
| Junction pause | extra ticks after a path end (spline fit time) | 1 tick | 1–3 ticks |
| TX packet clock | period + jitter, independent phase | 6.5 ms | 5.5–9 ms |
| TX green snapshot | refresh every 30 000 µs checked once per TX iteration; packet carries the previous snapshot | 36 ms | 30–40 ms |
| RX command apply | one command per RX iteration, ≥ 5 ms floor, blocking read semantics | 5 ms | 5–8 ms |
| RX idle | if no header within 30 ms → optional jump of blue to (0,0) | on | on/off |
| Network one-way | log-normal delay per packet, both directions | 0.1 ms | 0.05–1 ms; `vm` profile 1–15 ms |
| Client compute | delay between packet arrival and command send (our policy + Python + GC) | 0.3 ms | 0.2–3 ms, plus rare GC spikes 5–20 ms |
| Packet effects | dropped observation, duplicated observation, dropped command (TCP itself never drops; models desyncs/reconnects) | 0 | each 0–1 % |
| Observation noise | integer rounding always; optional ±1 px on green | rounding only | σ 0–1 px |
| Geometry | pane size, hence seed range | 1520×1170 | W 1200–1900, H 800–1200 |
| Semantics toggles | strict vs ≥ comparison; end-test strictness; bytes 8–15 = |diff| vs blue position; TCP-C-changes-N | strict / strict / |diff| / no | each randomised 50/50 |

All of this makes the **effective control delay d random, non-integer and time-varying** (≈ 8–14 ticks nominal, with
stall-driven outliers), which is what the delay estimator and the delay-aware SAC are for. Every disturbance is seeded, so a
run is reproducible from `(config hash, seed)`.

Timing profiles (`configs/sim_profiles.yaml`):

- `ideal`: no jitter, no stalls, fixed phases, d ≈ constant → for unit tests and the oracle
- `nominal`: the SPEC §8 nominal column, small jitter, stalls at p = 0.1 %
- `vm`: nominal + 1–15 ms network latency and heavier jitter (Windows VM ↔ Mac host)
- `harsh`: upper ends of every range, stalls at p = 0.5 % up to 60 ms, packet effects at 1 %
- `ood`: beyond the training ranges (tick 10 ms, stalls 80 ms, d up to 20 ticks) → generalisation check only

## Domain randomisation schedule
- Per episode, sample: timing profile parameters, N ∈ [100, 500] (weighted towards 100), size ∈ [10, 100]
  (weighted towards 10), seeds.
- **Curriculum:** start with `ideal`, N = 300, size = 50 → widen to the full ranges over the first ~20 % of training.
- **Evaluation** uses fixed seeds and fixed profile grids (06).

## Environment API

```python
env = ChaseEnv(backend="sim" | "tcp", num_envs=B, profile="nominal", policy_mode="pure|residual|delay_aware")
obs, info = env.reset(seed=...)
obs, reward, terminated, truncated, info = env.step(action)   # batched arrays
info: {error_pct_path, ex, ey, d_true (sim only), d_hat, path_idx, junction}
```

- `step()` advances until the **next new green observation**. Duplicate packets update timing statistics
  only. Skipped ticks are still scored: the simulator scores every L2 tick, including ones the agent never saw.
- The TCP backend: `TCP_NODELAY`, non-blocking socket, fixed 20 B framing checked by the CRLF terminator,
  always acts on the newest packet, at most one `P` per new green, reconnects on desync.

## Fidelity checks (unit tests + P6)
- Rendering `data/aaa` / `bbb` reproduces plausible "Paths Traced" plots.
- The stub server passes a protocol round-trip test with the real client code.
- Real vs simulated on Windows (P6): distributions of d, of Δt between observations, of green speed per tick,
  and when the flags fire at the tolerance edge (Kolmogorov–Smirnov / quantile comparison).
