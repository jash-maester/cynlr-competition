# 03 — Classical Baselines (Kalman / α-β-γ / Smith predictor)

These are real competitors, not throwaway baselines. They also supply the **base forecast** for residual SAC.

## Ladder

| ID | Method | Idea |
|---|---|---|
| B0 | Echo | cmd = gₜ. Shows how bad lag is |
| B1 | Finite-difference lead | cmd = gₜ + d̂·v̂ + ½d̂²·â from the last 3–4 points |
| B2 | Polynomial fit | Least-squares quadratic/cubic over a sliding window, reset at junctions, extrapolated d̂ ahead |
| B3 | α-β-γ filter | Steady-state constant-acceleration Kalman filter; gains tuned per N |
| B4 | Kalman CA / CJ | Constant-acceleration and constant-jerk (3rd-order) models, per axis; Q/R tuned on the simulator |
| B5 | IMM | Interacting multiple models: {CA, CJ, "junction" high-noise} → handles path junctions |
| B6 | Spline-aware fit | If SPEC confirms uniform-parameter B-spline resampling: fit the path's structure since the junction → near-exact extrapolation |
| **S** | **Smith-predictor wrapper** | Any of B1–B6 + an **online delay estimator** → forecast ĝ₍ₜ₊d̂₎, where d̂ counts the actual pipeline delay |

## Delay estimator (shared by S, residual SAC and delay-aware SAC)

```
send cmd c_k at wall time τ_k  ──►  first packet with b == c_k arrives at τ'_k
                                     (make commands unique: ±1 px dither if cmd == previous)
d_k = (τ'_k − τ_k) / T̂₂   (and in "green ticks": green index at landing − index the cmd was based on)
d̂  = EWMA / sliding-window median of d_k;   σ_d = robust spread (MAD)
T̂₂ = estimated green tick period (median Δt between distinct green values)
```
- Output: d̂ (non-integer), σ_d, T̂₂.
- **Fractional delays:** forecast at a non-integer horizon with the continuous-time model (F(Δt) = e^{AΔt}).
- **Choosing the target under uncertainty:** instead of aiming at the mean of the forecast, choose the command that
  **maximises P(inside box)** over the distribution of d and the forecast covariance. Evaluate ~16
  candidate horizons and take the tolerance-aware best (a cheap, closed-form Gaussian box probability).

## Junction handling
- Detection: the innovation spike / residual of the model fit is above a threshold, or the L2 index resets (sim only,
  for labels).
- After a junction: reset the fit window; the IMM switches to the high-noise model; widen σ.
- Fallback "hedge" command while velocity is unknown: stay at the last known point (P₀' = previous end, 🟡)
  plus the prior mean velocity from the seed distribution.

## Tuning
- Grid search / CMA-ES over (Q, R, window, gains) on the simulator's training seeds, per timing profile, minimising
  Error %. Freeze the parameters and evaluate on held-out seeds.

## Expected outcome
- B0 fails badly at N = 100 / size = 10.
- S+B4/B5 probably gets close to < 1 % in `nominal`; the remaining errors cluster at **junctions** and **delay
  spikes**. That is where the residual SAC should gain.
