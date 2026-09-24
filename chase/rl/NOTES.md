# chase/rl — NOTES (RL-1, RL-2)

## Design decisions
- Pure PyTorch/NumPy SAC (Haarnoja v2, auto-temperature). `networks.py` / `replay.py` / `normalizer.py` / `sac.py` / `trainer.py`
  plus `utils.py` (YAML default+override loader, CPU latency benchmark). No global state; every number comes from `configs/`.
- Actor log-prob uses the stable form `log(1 - tanh(u)^2) = 2(log 2 - u - softplus(-2u))`; `log_std` clamped to [-5, 2].
  `last_layer_zero_init=True` zeroes the output layer so the initial deterministic action is exactly 0 (residual policies).
- Replay buffer stores `disc = gamma^m` alongside each transition so SAC's target is `r + disc * (1 - done) * V(s')` for
  both 1-step and n-step; n-step windows are kept per env stream and flushed on *any* episode end (terminated or
  truncated) with truncated horizons. `done` is only ever the terminated flag, so truncations still bootstrap.
- Batched env convention: `step()` auto-resets and returns the pre-reset observation in `info["final_obs"]`; the trainer
  uses it as `next_obs`. `GymVecEnv` wraps single Gymnasium envs this way and rescales [-1, 1] actions to the Box bounds.
- Raw observations are stored in the buffer; normalisation (running Welford/Chan stats) is applied at sample time with
  the *current* stats, so old transitions are never stale. The normaliser is frozen during eval and baked into the
  exported TorchScript actor (`obs -> clip((obs - mean) / std) -> tanh(mu)`), so the real-time client feeds raw obs.
- UTD may be fractional (update "debt" accumulates `utd * B` per batched step). Eval seeds start at 100000.

## Deviations from plans/04-sac.md
- gamma 0.99 (Pendulum) in `sac_default.yaml`; Chase configs will set 0.9. Warm-up 10k/B=32 in the default; the
  sanity configs override to warm-up 2k / B=4 (Pendulum) and 1k / B=8 (toy lead) because the budget is 30k steps.
- Toy-lead env: velocity is `u * v_max`, `u ~ U[-1, 1]`, `v_max = 0.2`; the target bounces off +-1 so the absolute
  commanded position stays in the action range. Obs = `(p_t, p_t - p_{t-1}, a_{t-1})`, reward `-|a - p_{t+1}|` for d = 1.
- `torch.jit.script` is deprecated in torch 2.14 but still works; kept because the real-time client needs a
  self-contained CPU module. `torch.export` is the migration path if it disappears.

## Measured sanity results (Apple M2, CPU, 4 torch threads, seed 0)
- Pendulum-v1 (B=4, UTD 1, batch 256, lr 3e-4, 10 deterministic eval episodes, seeds 100000+): eval return
  2k −1461 (random) | 4k −619 | 6k −206 | 8k −216 | **10k −192 (threshold −200 crossed)** | 14k −189 | 20k −177 |
  26k −171 (best) | 30k −186. Wall 118 s for 30k steps (~254 env-steps/s including 28k updates).
  Note: with only 4 eval episodes the fixed eval seeds happened to be hard starts (−240 to −310 each) and the mean
  sat at −260 while the same checkpoint scored −142 over 20 other seeds; `sac_pendulum.yaml` uses 10 episodes.
- Toy lead (B=8, v_max 0.2, d=1, horizon 30): echo policy mean|err| 0.110, optimal lead 0.011 (bounces), SAC after
  30k steps **0.017** over 64 eval episodes (threshold 0.05; < 0.05 from 6k steps). Learned lead at p=0:
  v=−0.2 → −0.188, v=−0.1 → −0.096, v=0 → +0.007, v=+0.1 → +0.107, v=+0.2 → +0.211. Wall 118 s.
- Scripted actor (256-256 MLP + normaliser), single obs, CPU, 1 thread, `inference_mode`: mean 0.014 ms,
  p95 0.015 ms (budget 0.3 ms).
