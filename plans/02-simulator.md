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

## Timing model (the part that matters most)

The simulator runs in **continuous time** (events on a microsecond clock), not in fixed "ticks":

| Event source | Model | Default (❓ until P0/P6) | Randomisation range |
|---|---|---|---|
| L2 green tick | period T₂ + jitter | from SPEC | T₂·(1 ± 5 %), jitter σ ∈ [0, 2] ms |
| L4 obs send | period T₄, independent phase | from SPEC | phase ~ U[0, T₄), jitter σ ∈ [0, 2] ms |
| L3 cmd read | blocking read; applied when a frame completes | from SPEC | extra wait ∈ [0, T₂] |
| Network one-way | δ_net | 0.1 ms (localhost) | LogNormal, median ∈ [0.1, 5] ms; VM/LAN profile up to 15 ms |
| Agent compute | δ_cpu | measured from our policy | ∈ [0.2, 3] ms |
| Latency spikes | Windows UI thread / GC stalls | — | p ∈ [0, 0.5 %] per tick, 10–60 ms |
| Packet effects | dropped obs, duplicated obs, dropped cmd | 0 | each ∈ [0, 1 %] |
| Obs noise | integer rounding (always) + optional ±1–2 px | rounding | σ ∈ [0, 1] px |

The **effective delay d** (in green ticks) is therefore random, non-integer and varies over time, which is
what delay-aware methods are for. Timing profiles:

- `ideal`: no jitter, d = 1
- `nominal`: best guess from SPEC + localhost
- `vm`: extra network latency and jitter (a Windows VM talking to the Mac host)
- `harsh`: upper ranges + spikes
- `ood`: beyond the training ranges (tests generalisation)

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
