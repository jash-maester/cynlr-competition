# 01 — Problem Formulation (POMDP)

## Core insight

The blue dot is **set straight to** the commanded position (L3 writes `BLUE.Position` directly; 🟡 confirm in P0).
So blue has no inertia, and the difficulty is:

1. **Latency:** a command built from green at tick t lands at t + d, where d is random and ≥ 1.
2. **Three loops that aren't synchronised:** green moves (L2), observations are sampled (L4) and commands are
   applied (L3) on different clocks.
3. **Junctions:** a new random path starts with a new, unknown velocity.
4. **Tight tolerance:** at N = 100 samples per path and < 1 % error, **at most 1 miss per path** is allowed.

So this is mainly a forecasting problem under delay, with a control layer on top. Classical predictors do most
of the work; RL's job is the residual: junctions, curvature spikes, random delay.

## Hidden state sₜ

| Component | Symbol | Observable? |
|---|---|---|
| Current path (seed points / spline) | P₀..P₃ | Can be inferred from green history |
| Index along the path | i ∈ [0, N) | Can be inferred (junction detection) |
| Speed (samples per path), size | N, s | Known if we set them via `C` |
| Blue position (last accepted command) | b | ✅ observed |
| Loop phases (L2, L3, L4) | φ₂, φ₃, φ₄ | ✗ hidden |
| Commands in flight (socket buffers, L3 queue) | q | ✗ hidden; estimated from the echo |
| Random-generator state (next path) | — | ✗ |

## Observation oₜ (vector given to the policy)

All positions are **relative to the latest green position gₜ** and **scaled by the tolerance**, so the policy
behaves the same anywhere on screen and at any size.

```
oₜ = concat(
   (gₜ₋ⱼ − gₜ)/tol,  j = 1..K            K = 8     green history → velocity, acceleration, curvature
   (bₜ − gₜ)/tol                           current tracking error
   exₜ, eyₜ                                error flags
   (aₜ₋ⱼ − gₜ)/tol,  j = 1..M            M = 4     action buffer (makes a fixed delay Markov)
   (ĝₜ₊d̂ − gₜ)/tol                         classical forecast (residual / delay-aware variants)
   d̂, σ_d                                   online delay estimate and its spread (delay-aware variant)
   N/500, s/100                             task parameters
   Δt_obs                                   time since the previous packet (jitter)
   τ_path = steps since detected junction, clipped   (junction awareness)
)
```
About 45 dimensions; an MLP is enough. A GRU encoder is an optional variant (05).

## Action aₜ

```
aₜ ∈ [-1, 1]²   (tanh-squashed Gaussian, SAC)
cmd = clip_screen( round( base + α · aₜ · tol ) )
   pure SAC:      base = gₜ                  α = 4   (must learn to lead the target itself)
   residual SAC:  base = ĝₜ₊d̂ (Kalman/Smith)  α = 1   (learns a correction only)
```
- One `P` command per **new green observation**. Never more, or the L3 queue backs up.
- `C` (speed/size) is **not an action**: that would be reward hacking. The env uses it only to set difficulty.

## Transition T

```
L2 tick  (period T₂):  i ← i+1;  gᵢ = round(Spline(P, i/N));  at i = N → new seeds (P₀' = last point? ❓)
L3 read  (period T₃):  if a full 13 B command is buffered → b ← cmd  (after network delay δ_net)
L4 send  (period T₄):  packet = (g, b, ex, ey) sampled at that instant
agent:                 compute time δ_cpu, then send
effective delay d = (δ_cpu + δ_net + L3 wait + L2/L4 phase) / T₂   → random, sometimes > 1
```

## Reward rₜ

```
rₜ = − 1[exₜ ∨ eyₜ]                                  (the true metric)
     − λ · ((dxₜ/tolₓ)² + (dyₜ/tolᵧ)²)               λ = 0.1, dense shaping
     − μ · ‖aₜ − aₜ₋₁‖²                               μ = 0.01, anti-chatter (optional)
```
- The reward is computed **at the tick where the action takes effect**. In the simulator the true
  command→tick mapping is known, so the reward is credited to the right action. In the real app we recover the
  mapping from the **blue echo**: a packet whose b equals a command we sent tells us when it landed. This also
  gives the delay estimator its data.
- We report **Error %**, never the return.

## Episodes
- Logged episode = one path (N ticks). Paths **run on continuously** in the app, so a path end is
  **`truncated`** (bootstrap), not `terminated`.
- Training episodes can span several paths (e.g. 3–5) so the policy sees junctions from both sides.
- γ = 0.9, because an action's effect lasts only about d ticks.

## Transition tuple used by SAC

```
( oₜ , aₜ , rₜ , oₜ₊₁ , done=truncated? )     with rₜ already aligned to when aₜ took effect
```

## Agent–environment loop

```
 L2:  g₀─────────g₁─────────g₂─────────g₃──────  (green, period T₂)
 L4:      o(g₀)───────o(g₁)───────o(g₂)──────     (obs, own phase: may duplicate/skip)
 agent:        ▲ build oₜ → π → aₜ ─► send 'P'
 L3:                       ▲ read → b = cmd       (lands ~d ticks later)
 score:                              ✓/✗ vs g₂    ⇒ aim at g₍ₜ₊d₎, not gₜ
```
