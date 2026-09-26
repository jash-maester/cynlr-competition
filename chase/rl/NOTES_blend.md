# NOTES: blend-gate SAC on jpf, and the broad-randomisation wave (2026-09-25)

Code: `chase/rl/blend.py`, `env.action_mode: blend` in `chase/rl/residual.py`, and `JunctionPFController.expose_lead`
in `chase/classical/junction_pf.py`. Configs: `configs/sac_blend_jpf.yaml`, `configs/sac_residual_jpf_dr.yaml`,
`configs/sac_pure_dr.yaml`. Tests: `tests/rl/test_blend.py` (10).

## Why a gate

jpf is lead everywhere except a window around each junction. Inside the window, a particle filter hedges over the
new path. Its junction-time prediction breaks under UI-thread stalls, and there lead would have done better.
Residual SAC on jpf (NOTES_residual_jpf.md) can only move jpf's command by ±scale. The gate lets the policy choose
how far to trust the filter, anywhere between jpf and lead, and still add a residual on top.

## Mapping (`action_mode: blend`, act_dim 3)

The action is `a = (a_x, a_y, a_g)` in [-1, 1]³. From the same `command()` call, jpf gives two commands:

- `c_jpf`: the command jpf sends.
- `c_lead`: the command its internal lead would have sent.

The sent command is:

    g   = min(1, 1 + a_g)                        # a_g >= 0 -> g = 1 (jpf); a_g = -1 -> g = 0 (lead)
    cmd = rint(c_lead + g (c_jpf - c_lead) + (a_x, a_y) * scale_mult * 2T), clipped to the inset box

- **Where `c_lead` comes from.** `expose_lead` defaults to off, and `install_blend` switches it on for every
  controller in the bank. Inside the window, `lead_cmd` is `pane.clip(lead target + offset)`, computed with
  `smith.target`. That call has no side effects: nothing is recorded, and lead's dither is not applied. Outside
  the window it is the returned command, which is lead's own, so `c_lead == c_jpf` there.
  - The zero-init test compares a blend env (`expose_lead` on) with a plain jpf env over 600 steps and checks
    that every command is identical. So the extra call does not change jpf's behaviour.
  - Bases without `lead_cmd` (such as `lead`), and controllers the guard held back this step, fall back to
    `c_lead = c_jpf`.
- **Zero-initialised actor.** The deterministic action is 0, which gives g = 1 and no residual. The env then
  sends jpf's commands exactly (tested).
- **g = 0 with a zero residual.** Every command sent is lead's, box-clipped (tested). Compared with a lead-base
  env on the same seed, over 99.9 % of commands match. The rare mismatch comes from jpf dithering its own
  in-window commands. That changes the delay log, so a later dithered command can differ.
- **Implementation: instance hooks, no change to `chase/envs`.**
  - `build_env` builds a residual-mode env over the jpf bank, then calls `install_blend`. That sets
    `env.act_dim = 3`, replaces `command_from_action`, and wraps `step` to add the blend fields to `info`
    (next bullet).
  - `sync_base_commands` is installed after the blend hook. So jpf's `DelayEstimator` logs the command actually
    sent (lead's or the blend), not jpf's own (tested at g = 0).
  - Everything else is the residual path unchanged: the guard's ack source, window-aware shaping, and the
    features.
- **Logged fields.**
  - Per step, `info` gets `blend_g`, `blend_in_window` (jpf reported `jpf_in_window` for this command),
    `blend_lead` and `blend_jpf`.
  - `train.csv` gets `train_g_mean`, `train_g_in_win`, `train_g_out_win` and `train_win_frac`.
  - `eval.csv` and `summary.json` get the matching `eval_*` columns.
  - The console log prints `g … (win … / out …)`.
- **`scale_mult` is set in the env.** It comes from `env.blend.scale_mult` (0.5), not `residual.scale_mult`.
  The trainer does not rescale blend actions, so `scripts/evaluate.py`'s `sac:` route (`build_env` →
  `install_blend`) maps actions exactly as training does.
- **New observation block: `features.lead_delta`.** It is `(c_jpf − c_lead) / 2T`, clipped at ±5, 2 dims,
  appended last. It shows what the gate blends. obs = 154 (residual jpf) + 2 = **156**.
- **`target_entropy` is −6.** That keeps the residual jpf's −2 per action dim.
- **`l2_penalty` 0.005 applies to all 3 dims.** So a_g also pays `0.005·a_g²`, a small prior toward jpf.

**Caveat: g outside the window.** Outside the window `c_lead == c_jpf`, so g does not change the command there.
The critic sees no effect from a_g, and a_g drifts under the entropy bonus and the L2 prior. Only
`train_g_in_win` / `eval_g_in_win` mean anything. The overall mean does not. In the 3k-step dry run, the
stochastic `train_g_mean` was 0.7–0.87 and the deterministic `eval_g_in_win` was 0.95.

## Broad randomisation (all three configs)

- **Profiles.** Every env draws a new profile at each reset (every 10k slots per env):

  | profile | weight |
  |---|---|
  | nominal | .25 |
  | realistic | .20 |
  | s_relaxed | .15 |
  | s_heavy | .10 |
  | f_rxslow | .10 |
  | f_jitter | .05 |
  | f_loss | .05 |
  | f_spikes | .05 |
  | harsh | .05 |

  Draws are systematic and seeded from the reset seed (`ResetRandomiser`). The mix starts after 10 % of
  `total_steps`. Before that, training uses nominal only.
- **Every new profile name works.** `load_profiles` has all 19. `VecTwin.reset(mask)` draws per-env timing
  arrays from the swapped profile. Every timing field is per env (`self.tp[...][e]`): stalls, drops, spikes,
  noise, RX floor and client compute. So each mixed profile really applies.
- **Base tuning.** The base uses lead's nominal-tuned knobs in every env, because a client does not know its
  profile.
- **Cells.** Each env draws one of {(200,50) .4, (100,10) .3, (300,25) .3}.
- **Shared settings.** Guard on, command clock 5.5 ms, aligned rewards with n-step 3, B = 16, 2 threads.
- **jpf-based configs.** `shaping_in_window: false`, the same jpf_* and flag/blue features as
  sac_residual_jpf.yaml, and delay features.
- **Pure.** No base, so no base_diag, base_lead or jpf features, and the lam term always applies. It keeps flag
  history, transitions, flag_blue 8 (relative to the pure base) and delay features.
  Its SAC settings come from sac_pure.yaml: uniform warm-up of 10k steps, lr 3e-4, α0 0.2.
- **Evaluation.** Every 100k steps: 16 envs × 48 paths, mixed cells and profiles, with the same draw for each
  seed. The final eval is 96 paths on seed 100001.
- **Budget.** `wall_budget_s: 8400` (2 h 20 min) stops the loop, then the final evals run. `total_steps`
  1.5M is only an upper bound; the wall budget binds first.

## Dry runs (3k steps, B = 16, `nice 15`, 3 in parallel while the 6-worker noise sweep ran)

| config | obs_dim | act_dim | env-only (a = 0) | train steps/s (with updates) | NaN |
|---|---|---|---|---|---|
| sac_residual_jpf_dr | 154 | 2 | 1.40k/s | 85–94 | none |
| sac_blend_jpf | 156 | 3 | 1.42k/s | 83–91 | none |
| sac_pure_dr | 130 | 2 | 4.93k/s | 109–118 | none |

The machine was contended, so these rates are lower bounds. The earlier residual_jpf runs reached 155–200
steps/s with 3 runs and no sweep. With 5 runs in parallel, expect about 90–130 steps/s, which is about
0.8–1.1M steps in 8400 s.

## Launch (the orchestrator launches; from the repo root)

    nohup uv run python scripts/train_sac.py --config configs/sac_residual_jpf_dr.yaml --seed 0 > runs/residual_jpf_dr_seed0.log 2>&1 &
    nohup uv run python scripts/train_sac.py --config configs/sac_residual_jpf_dr.yaml --seed 1 > runs/residual_jpf_dr_seed1.log 2>&1 &
    nohup uv run python scripts/train_sac.py --config configs/sac_blend_jpf.yaml --seed 0 > runs/blend_jpf_dr_seed0.log 2>&1 &
    nohup uv run python scripts/train_sac.py --config configs/sac_blend_jpf.yaml --seed 1 > runs/blend_jpf_dr_seed1.log 2>&1 &
    nohup uv run python scripts/train_sac.py --config configs/sac_pure_dr.yaml --seed 0 > runs/pure_dr_seed0.log 2>&1 &

Run directories are `runs/<tag>_pmix_smix_seed<N>_<hash>/`, with tags `residual_jpf_dr`, `blend_jpf_dr` and
`pure_dr`. Each run appends one row to `runs/registry.csv` at the end.

## Caveats

- **g = 0 and lead's dither.** At g = 0, lead's in-window command is sent without lead's dither. The sync logs
  what was sent, and the delay estimator still matches the echoes, as with residual SAC.
- **Deployment is wired (2026-09-26).** `LiveSacPolicy` / `export_policy.py` / `run_live.py --policy sac` load blend
  runs (bundles `deploy/blend_jpf_s1`, `deploy/blend_jpf_sa_s1`; 0 differing commands vs the eval env,
  `chase/live/NOTES_live.md`). The blend env now clips to `env.clip_hi()` (the growing far edge of the clip-box fix,
  which had missed this hook; the blend runs trained with the fixed nominal edge, which only binds on panes wider
  than 1520 px).
- **The periodic eval is noisy.** It is 48 mixed paths. Judge runs with `scripts/evaluate.py` over the sweep's
  profiles × cells.
