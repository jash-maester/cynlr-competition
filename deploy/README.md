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
