# Chase the Dot as a reinforcement-learning problem

How the task is modelled, from first principles to what is implemented, with the choices made along the way and why.
Companion documents: `reports/COMPARATIVE_STUDY.md` (every approach tried and how they compare), `reports/REPORT.md`
(full technical report), `re/SPEC.md` (the recovered behaviour of the app).

---

## 1. The system in one picture

```
 ┌──────────────────────────── the app (Windows, LabVIEW) ──────────────────────────────┐
 │                                                                                       │
 │  UI loop  (every ~5.5 ms "tick")                                                      │
 │    ├─ moves the GREEN dot one point along a random smooth path                        │
 │    │     path = 4 seeds (last end point + 3 uniform random points) → 3 straight       │
 │    │            ramps of N points → least-squares cubic B-spline → 3N−1 points        │
 │    ├─ SCORES: miss if |(green + Sg)/2 − (blue + 20)/2| > T on x or y                  │
 │    │          Error % = misses ÷ ticks, reset at every new path                        │
 │    └─ at the end of a path: new random path starting where the old one ended          │
 │                                                                                       │
 │  TX loop (every ~6.5 ms) ──► packet: [green (36–72 ms OLD) | |g−b| | flags (FRESH)]   │──┐
 │  RX loop (≥ 5 ms/command) ◄── 'P' command: blue top-left (x, y), applied as is        │◄┐│
 └───────────────────────────────────────────────────────────────────────────────────────┘ ││
                                                                                  TCP 6102 ││
 ┌──────────────────────────── our client (the agent) ───────────────────────────────┐    ││
 │  every 5.5 ms (own command clock, in-flight guard):                                │    ││
 │     read newest packets ──► build observation ──► policy ──► send one 'P' command ├────┘│
 │                        ◄───────────────────────────────────────────────────────────────┘
 └────────────────────────────────────────────────────────────────────────────────────┘
```

The blue dot has **no dynamics**: the app writes whatever position we send. What makes the task hard is
**information and timing**, not control authority:

- The green position we see is a snapshot **36–72 ms old** (7–14 UI ticks).
- The hit/miss **flags are fresh** (current tick), but they are 1 bit per axis.
- When a path ends, a **new random path** starts; we cannot see it for 36–72 ms.
- Three clocks (UI, TX, RX) run unsynchronised, with jitter and occasional UI-thread stalls.

## 2. One control step on the timeline

```
 UI ticks   |  g0   |  g1   |  g2   |  g3   |  g4   |  g5   |  g6   |  g7   |  g8   |  g9   | ...
 (5.5 ms)      ▲ scored every tick against whichever blue command is active

 TX packets     p(g_old)        p(g_old)        p(g_new snapshot = g2)       p(...)
 (6.5 ms)       │ green 36–72 ms old, flags fresh

 client      ───┼──[obs]→π→send c_k ─────[obs]→π→send c_k+1 ──────────── (every 5.5 ms)
                │                │
 RX apply                        └──► c_k becomes the blue ~1–6 ms later, stays active
                                      until c_k+1 is applied  ⇒  credit for c_k = the ticks
                                      during which c_k was the blue (credit-aligned reward)
```

## 3. The POMDP

This is a **partially observable** MDP: the quantities that decide the best command (the true current green, the
future path, the phase of the app's clocks) are hidden.

### 3.1 Hidden state s_t

| Component | Meaning |
|---|---|
| Current path (4 seeds, spline, 3N−1 points) and index along it | where the green is and will be |
| N (speed setting), Size % | per-tick motion, tolerance T, green size Sg |
| Phases of the UI, TX and RX loops; stall state | when ticks, packets and command applications happen |
| Snapshot buffer, packets in flight | what the client will see next |
| RX command backlog, active blue position | what is actually being scored |
| RNG state of the next path | the unknown future after the next junction |

### 3.2 Observation o_t (what the policy sees; all computed from packets and our own commands)

| Block | Dim | Contents | Used by |
|---|---|---|---|
| Base (`chase/envs/obs.py`) | 56 | last 8 distinct green snapshots (dx, dy, age) relative to the newest; timing scalars; last 6 commands (relative, with ages); fresh flags ex, ey and recent flag rate; \|diff\|/2T; 2T, Sg, Sg − 20; absolute position in the pane; steps since a detected junction | all |
| Residual extras (`chase/rl/features.py`) | +48 | 16-packet flag history; flag-transition ages and run lengths; base-controller diagnostics (delay d̂ and spread, forecast horizon, σ, velocity, junction age, in-flight count); the base's lead vector | residual SAC |
| Delay features (`chase/rl/delay_aware.py`) | +6 | d̂ and spread in ticks, in-flight count, snapshot age, expected landing tick | delay-aware / jpf variants |
| Flag-blue history | +32 | last 8 packets' (ex, ey, scored blue − base target) | jpf variants |
| `jpf` state | +12 | in-window flag, predicted ticks to path end (+ validity), p0 estimate, posterior target, P(inside), posterior spread, #snapshots/#flags since junction, timing uncertainty | jpf variants |

Totals: pure SAC 92, residual on `lead` 104, delay-aware 110, residual on `jpf` 154. Everything is normalised by
quantities the client estimates itself (2T, per-snapshot speed, pane size), and a running mean/std normaliser
(frozen at evaluation) is applied on top.

### 3.3 Action a_t ∈ [−1, 1]^k (continuous; tanh-squashed Gaussian policy)

| Mode | k | Command sent | Idea |
|---|---|---|---|
| Pure | 2 | `green_newest + (Sg − 20) + a · (d_max·v_tick + 2T)` | the policy must learn to lead the target by itself |
| Residual | 2 | `base(t) + a · 0.5 · 2T` | a classical controller does the heavy lifting; SAC learns a bounded correction. Zero-initialised output ⇒ step 0 is exactly the base |
| Blend-gate (overnight, 2026-09-25) | 3 | `lead + g·(jpf − lead) + (a_x, a_y) · 0.5 · 2T`, `g = min(1, 1 + a_g)` | the policy learns **when to trust** the junction particle filter (`jpf`) vs plain `lead`, plus a correction. Zero-init ⇒ pure `jpf` |
| Send gate (implemented, not trained) | 3 | re-send the previous command if a_3 < 0 | the policy decides whether to send |

Continuous actions are natural here: the command is a pixel position, and the needed precision is sub-box
(the box is ±0.8 … ±52 px). This is why SAC (not DQN) was chosen (§5).

### 3.4 Transition

Given by the app, reproduced by the digital twin (`chase/sim/core.py`): the blue becomes our command when the RX loop
applies it; the green follows its path tick by tick; a new random path starts at each path end; clocks jitter and
occasionally stall. **Our action does not change the green or the future path**, only which ticks are hits.

### 3.5 Reward

Per scored UI tick: `r = −1[miss] − λ·((dx/2T)² + (dy/2T)²)`, with λ = 0.1 and (dx, dy) the true centre differences.

- **Credit alignment:** command c_k is credited with the mean reward over the ticks during which c_k was the active
  blue. The environment knows this from the twin; it arrives 1–2 steps after sending.
- In the `jpf` variants the shaping term is switched off inside the junction window (it would discourage the
  hedge, which deliberately aims off-centre).
- Reported numbers are always **Error %** (the app's own metric), never the return.

### 3.6 Episodes and discount

Paths run continuously, so this is a **continuing task**: a path end is a *truncation* (the value bootstraps),
never a termination. γ = 0.9 (a command only matters for the next few ticks); 3-step returns in the latest variants.

## 4. From simulator to policy to real app

```
  re/SPEC.md ──► digital twin (VecTwin, B envs, µs event clock, noise profiles)
                     │
                     ▼
           ChaseEnv (Gymnasium API): obs builder · command clock 5.5 ms · in-flight guard
           base controller (lead / jpf) · credit-aligned reward · per-reset cell & profile randomisation
                     │ (o, a, r, o')
                     ▼
           AlignedCollector ──► replay buffer (1 M, n-step) ──► SAC update (twin Q, auto-α, Polyak)
                     ▲                                               │
                     └──────────── actor (256-256 MLP) ◄─────────────┘
                     │
                     ▼ export (TorchScript actor + frozen normaliser + base knobs)
           deploy/<bundle> ──► scripts/run_live.py --policy sac ──► real app on Windows (TCP 6102)
                                 (sends exactly the commands the evaluation env sends: 0/2,996 differ)
```

SAC implementation (`chase/rl/`, no RL libraries): twin critics with LayerNorm, tanh-Gaussian actor, automatic
temperature (target entropy −4 for the residual), Polyak τ = 0.005, lr 3e-4 (critic) / 1e-4 (actor), batch 256,
UTD 0.5, γ 0.9, 50k-step critic warm-start around the base, L2 penalty 0.005 on the residual.

## 5. The choices, as a decision tree

```
 Can we run the app?  ── no (Windows only, no machine)
   └─► recover the app's behaviour from the binary  → re/SPEC.md (confidence-tagged, independently reviewed)
         └─► build a digital twin + noise profiles for every unknown
               │
 Which RL framing?
   ├─ MDP on green position ✗ (green is 36–72 ms stale → hidden state) → POMDP with history features ✓
   ├─ Discrete actions / DQN ✗ (pixel commands, sub-box precision; grid of actions too coarse or too large)
   ├─ PPO ✗ (on-policy, sample-hungry; real-app fine-tuning would need off-policy) 
   └─ SAC ✓ (continuous, off-policy, sample-efficient, stable with auto-temperature)
               │
 What does the policy output?
   ├─ Pure absolute command  → works (1.28–1.30 % at (200,50)) but per-cell and does not transfer
   ├─ Residual on a classical base ✓ → safe start (zero-init = base), faster learning, bounded risk
   │     └─ which base?  lead (1.5 %) → jpf (better base ⇒ better result)
   └─ Blend-gate ✓ (overnight) → let SAC decide when to trust jpf's junction hedge
               │
 How to assign credit under delay?
   ├─ Proxy reward from packet flags + n-step  → worse on both cells tested
   └─ Credit-aligned reward (ticks where each command was active) ✓
               │
 How to handle timing?
   ├─ One command per packet ✗ (UI ticks without a fresh command)
   ├─ Client command clock 5.5 ms ✓
   └─ In-flight guard ✓ (a clock faster than the app's RX loop builds a backlog → catastrophic)
               │
 Delay-aware extras (d̂ features, auxiliary forecast head)?  → no measurable gain; kept optional
               │
 Where does the error come from?  → ~85–90 % right after path junctions (the new path is unseen)
   └─► structured belief over the next path (particle filter over the recovered generation rule) = jpf
         └─► RL's job: refine it, and decide when to trust it under bad timing
```

## 6. Where RL genuinely helps here (and where it doesn't)

- **Mostly a contextual bandit.** Because the blue has no inertia and credit is aligned, the best command depends on
  the current belief about the green and barely changes future states. The critic is mostly a regression of the
  immediate reward. A well-designed estimator is therefore a strong baseline, and RL is best used *on top of* it.
- **The sequential, belief-state part** is the junction: what we command now changes which fresh flags come back,
  and those flags narrow down the new path. The active-sensing study measured this: flags cut junction misses by
  35–55 %, while deliberate probing (paying a miss for information) adds ≤ 0.08 pp.
- **Robustness decisions** (trust the structured filter or not; how aggressive to correct) depend on hard-to-model
  timing conditions; learning them from randomised experience is where SAC should add most. That is what the
  overnight blend-gate experiment tests.

## 7. Glossary

| Term | Meaning |
|---|---|
| Tick | one UI-loop iteration of the app (~5.5 ms): the green moves one point and the blue is scored |
| Junction | the tick where one random path ends and the next begins |
| `lead` | classical controller: velocity from the last two snapshots, aim where the green will be when the command lands |
| `jpf` | junction particle filter: `lead` between junctions; around a junction, hedges across hundreds of simulated candidate new paths drawn from the recovered generation rule, updated by snapshots and flags |
| Residual SAC | SAC outputs a bounded correction added to a classical controller's command |
| Blend-gate SAC | SAC also outputs how much to trust `jpf` vs `lead` |
| Profile | a set of timing/noise parameters for the twin (nominal, harsh, the s_* / f_* sweep, …) |
| Error % | the app's metric: missed ticks ÷ ticks per path; target < 1 % |
| Pass % | share of paths with Error % < 1 % |
