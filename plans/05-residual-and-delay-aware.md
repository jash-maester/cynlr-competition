# 05 — Residual SAC and Delay-Aware SAC

Three learned agents share the SAC core (04) and differ in observation, action base and training tricks.

| Agent | Base command | Extra inputs | Key idea |
|---|---|---|---|
| **A1 Pure SAC** | gₜ | green history + action buffer | Learns to lead the target from scratch |
| **A2 Residual SAC** | Smith/Kalman forecast ĝ₍ₜ₊d̂₎ | + forecast, filter covariance | Learns a correction on top of the classical predictor |
| **A3 Delay-aware SAC** | ĝ₍ₜ₊d̂₎ (or gₜ) | + action buffer, d̂, σ_d, Δt_obs | The delay is explicit in the state; credit alignment |

## A2 — Residual SAC (Johannink et al. 2019; Silver et al. 2018)

```
            ┌────────────── classical (frozen) ─────────────┐
 packets ──►│ Kalman/IMM  ──► Smith predictor ──► ĝ(t+d̂), Σ │──┐
            └──────────────────────▲─────────────────────────┘  │ base
                        delay est. │ d̂, σ_d                      ▼
 obs builder ──► oₜ ──► SAC actor ──► aₜ ∈[-1,1]² ──► cmd = base + α·aₜ·tol
```
- **Safe start:** the last layer of the actor is initialised to about 0, so the starting policy equals the classical
  baseline (same Error % at step 0).
- **Residual scale α:** a ramp 0 → 1·tol over training; a hard cap stops the correction from overriding the base.
- **Critic warm-start:** collect ~50k steps with the base (a = 0 plus exploration noise) before actor updates.
- **Regulariser:** a small L2 penalty on ‖a‖ keeps corrections minimal and interpretable.
- Explicit targets: the **junction moments** and **delay spikes**, where the base is weakest.

## A3 — Delay-aware SAC

Built in layers, cheapest first, keeping each layer only if it helps on the eval grid:

1. **State augmentation** (Katsikopoulos & Engelbrecht 2003): action buffer of the last M commands + d̂, σ_d.
   With a fixed delay this makes the problem Markov again.
2. **Credit alignment:** the reward for aₜ is the score at the tick where aₜ **took effect** (known in the simulator;
   recovered from the blue echo on the real app). Stops the credit being blurred across delays.
3. **Auxiliary forecast head:** the shared encoder also predicts g₍ₜ₊ₖ₎ for k = 1..4 (a supervised loss on replay data).
   Denser learning signal, better representations, and it can replace the Kalman forecast as a learned base.
4. **Delay-randomised training + a DCAC-style correction** (Bouteiller et al. 2021): resample stored
   trajectory fragments with different delays to build off-policy multi-step targets.
   *Stretch goal:* implement only if 1–3 leave a gap under the `harsh` profile.
5. **GRU encoder variant** (Ni et al. 2022): the recurrent policy infers the delay/phase implicitly; the replay stores
   sequences (length 16, burn-in 8). *Stretch goal.*

```
 oₜ (history, act-buffer, d̂, σ_d, Δt) ──► encoder (MLP | GRU) ──┬──► actor  (tanh-Gaussian)
                                                                ├──► twin Q (with aₜ)
                                                                └──► aux head: ĝ(t+1..t+4)
```

## Ablations (all on the same eval grid)
- A2 without warm-start / without initialising to zero
- A3 layers 1 → 1+2 → 1+2+3 (→ 4, 5)
- Train on `nominal`, test on `harsh` / `ood` (robustness)
- Echo base vs Kalman base inside the residual
