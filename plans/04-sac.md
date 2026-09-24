# 04 — Soft Actor-Critic, pure PyTorch

Hand-written: no Stable-Baselines3, CleanRL or other RL library. Only `torch`, `numpy`, and `gymnasium`
for the API types and the sanity-check envs.

## Components

```
chase/rl/
  networks.py   MLP, TanhGaussianActor (reparameterised, log-prob with tanh correction), TwinQ
  replay.py     vectorised ring buffer (NumPy, preallocated), uniform sampling, optional n-step
  sac.py        SAC agent: update(), act(), auto-entropy (α), Polyak targets, save/load
  normalizer.py running mean/std for observations (frozen at eval)
  trainer.py    collect with B envs → UTD updates → periodic eval → checkpoints/TensorBoard
```

## Algorithm (Haarnoja et al. 2018, v2 with automatic temperature)

```
for each env step (batched over B envs):
    a ~ π(·|o)   (uniform random for the first 10k steps)
    store (o, a, r, o', done_bootstrap)
    repeat UTD times:
        sample batch
        y = r + γ(1−d)(min(Q̄₁,Q̄₂)(o',a') − α log π(a'|o')),  a' ~ π(·|o')
        L_Q = Σᵢ (Qᵢ(o,a) − y)²
        L_π = E[α log π(ã|o) − min Qᵢ(o,ã)],  ã ~ π reparam
        L_α = −log α · (log π(ã|o) + H_target)
        θ̄ ← ρ θ̄ + (1−ρ) θ
```

## Hyperparameters (starting point)

| Param | Value | Note |
|---|---|---|
| γ | 0.9 | short horizon (01) |
| actor / critic | MLP 256-256, ReLU (LayerNorm on critic) | LayerNorm steadies the critic at high UTD |
| lr (π, Q, α) | 3e-4 | Adam |
| batch | 256 | |
| buffer | 1e6 | |
| τ (Polyak) | 0.005 | |
| target entropy | −dim(A) = −2 | |
| UTD | 1 → try 4 | |
| parallel envs B | 32 | vectorised simulator |
| warm-up | 10k random steps | |
| obs normalisation | running mean/std | |
| n-step | 1 (3 as an ablation) | |
| device | **CPU default**; MPS benchmarked | small MLPs are often faster on CPU than MPS |

## Sanity checks before touching the Chase task
1. `Pendulum-v1` reaches ≥ −200 return within 20k steps.
2. A 1-D toy tracking env with a known optimal lead (constant velocity, d = 1): SAC must learn a = +v.
3. Chase `ideal` profile, N = 300, size = 50: pure SAC should beat B0 (echo) clearly.

## Deployment constraints (the policy must fit inside the real-time budget)
- Actor-only inference, `torch.inference_mode()`, single-sample path under **0.3 ms** on CPU. Export the actor
  to TorchScript for the real-time client.
- Deterministic action at eval: tanh(μ).
- Measured inference time goes back into the simulator's δ_cpu range.
