# deploy/ — exported SAC policy bundles

Each sub-directory is written by `scripts/export_policy.py` and loaded by
`scripts/run_live.py --policy sac --bundle deploy/<name>` (no training code, no `runs/` needed). Bundles are
gitignored (only this README is tracked): copy the directory to the Windows machine with the repo.

```
uv run python scripts/export_policy.py runs/<run_id> --out deploy/<name>/ [--ckpt latest|best] [--profile P]
```

| file | content |
|---|---|
| `actor.ts` | TorchScript deterministic actor `tanh(mu)` (normaliser **not** baked in) |
| `actor_state.pt` | the same actor as a state dict + architecture (eager fallback if TorchScript fails to load) |
| `normalizer.npz` | frozen observation statistics (`mean`, `var`, `eps`, `clip`, `enabled`) |
| `policy.json` | everything resolved: action mode, base controller + knobs, feature configs, obs-builder settings, box, scoring, residual scale, the env's in-flight guard, training cell |
| `base_knobs.yaml` | the base controller's tuned knobs (frozen at export) |
| `config.yaml` | the run's training config (reference) |
| `selfcheck.npz` | 16 normalised inputs + the actor's outputs, replayed at load time (a different torch build must reproduce them to 1e-4) |
| `manifest.json` | run id, checkpoint + step, git commits (export / run), config hash, registry row + final eval, file hashes, the export-time twin check (commands identical to the eval env) and latency |

Check before a session: `manifest.json` → `verify.n_mismatch == 0`; the load prints the self-check deviation.

## Bundles (exported 2026-09-26 from `latest.pt`; re-export with the commands below)

Every bundle below was replayed against the evaluation env on twin seed 100000 at export (1500 steps): **0 differing
commands**. Latency = one `command()` (base + observation / features + normaliser + actor), measured on the Mac at
`nice 19` next to 5 training runs (load ≈ 17): an upper bound; the command clock is 5.5 ms.

| bundle | run | policy | trained on | command p50 / p99 | use it when |
|---|---|---|---|---|---|
| `pure_dr2_s0` | `pure_dr2_pmix_smix_seed0_3a9c7a` | pure SAC (no base; obs 130) | cells (200,50) (100,10) (300,25), broad noise mix incl. ±1 px + network hop | 0.47 / 0.84 ms | **extreme stalls** (≥ 40 ms @ ≥ 1 %): the only method without a junction clock to break (≈ 2.7 % vs 5–6.7 %) |
| `residual_jpf_sa_s0` | `residual_jpf_sa_dr2_pmix_smix_seed0_e779b1` | residual SAC on `jpf_sa` (scale 0.5·2T; stall + jpf + flag/blue + delay features; obs 159) | same | 1.68 / 3.75 ms | **relaxed stalls** (10–60 ms @ 0.2–0.5 %) at N ≥ 200 (1.34 % vs `jpf_sa` 1.65 at 200/50), or nominal as the SAC alternative to `jpf_sa` |
| `blend_jpf_s1` | `blend_jpf_dr_pmix_smix_seed1_d4ec48` | blend-gate SAC on `jpf` (a = (a_x, a_y, a_g), g = min(1, 1 + a_g) blends jpf's internal lead ↔ jpf, residual 0.5·2T; obs 156) | cells as above, wave-1 noise mix | 1.63 / 4.01 ms | **speed 100 / size 10** (fast, tiny target): best on 4 of 6 profiles, −1.3 pp vs `jpf` |
| `blend_jpf_sa_s1` | `blend_jpf_sa_dr2_pmix_smix_seed1_5fa555` | blend-gate SAC on `jpf_sa` (+ stall features; obs 161) | as `residual_jpf_sa_s0` | 1.76 / 4.46 ms | alternative for (100, 10) / (300, 25) under stalls (2 seeds: 10.76 / 1.98 % averages vs blend-on-jpf 10.02 / 1.99) |
| `residual_lead_s200z50_seed1` | `residual_lead_nominal_s200z50_seed1_2f8fd1` | residual SAC on `lead` (nominal only, 200/50) | (200, 50), nominal | ≈ 1.0 ms | the first live-SAC plumbing check (older, narrow training) |

Base knobs are frozen at export: `lead`'s nominal-tuned knobs (for `jpf` / `jpf_sa` they go to the internal lead,
through the tuned table in `policy.json`), as in training — a client does not know its timing profile. `jpf` /
`jpf_sa` build a path-spline table on `reset` (0.5–2.4 s, once per speed): start the policy before the session clock
matters. The `jpf`-family bundles cost ≈ 3× the pure / lead-base ones (the particle filter inside the junction
window: p99 is the in-window command); still well under the 5.5 ms clock on the Mac, but check `late ticks` on Windows.

```
uv run python scripts/export_policy.py runs/pure_dr2_pmix_smix_seed0_3a9c7a --out deploy/pure_dr2_s0 --force
uv run python scripts/export_policy.py runs/residual_jpf_sa_dr2_pmix_smix_seed0_e779b1 --out deploy/residual_jpf_sa_s0 --force
uv run python scripts/export_policy.py runs/blend_jpf_dr_pmix_smix_seed1_d4ec48 --out deploy/blend_jpf_s1 --force
uv run python scripts/export_policy.py runs/blend_jpf_sa_dr2_pmix_smix_seed1_5fa555 --out deploy/blend_jpf_sa_s1 --force
```

## Which bundle: the stall-level decision tree (`reports/MORNING_BRIEF.md`, `reports/COMPARATIVE_STUDY.md` §7)

```
 1. install app, start it, run:  uv run python scripts/sysid.py passive   (≈ 5 min; logs the stall distribution)
 2. read the stall stats:
      ≤ 10–40 ms @ ~0.1 %  → nominal holds → run jpf_sa (classical), then --bundle deploy/residual_jpf_sa_s0
      10–60 ms @ 0.2–0.5 % → --bundle deploy/residual_jpf_sa_s0 (best under relaxed stalls), jpf_sa as fallback
      ≥ 40 ms @ ≥ 1 %      → --bundle deploy/pure_dr2_s0
      speed 100 / size 10  → --bundle deploy/blend_jpf_s1 (--speed 100 --size 10)
 3. fit_profile.py → a 'windows' profile → re-run the sweep on it → pick per cell
```

The recommendation is provisional until the wave-3 seeds are evaluated (see the brief's status section).
