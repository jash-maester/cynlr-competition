"""Export a trained SAC run as a self-contained live-client bundle.

    uv run python scripts/export_policy.py runs/<run_id> --out deploy/<name>/ [--ckpt latest|best] [--profile P]
    uv run python scripts/run_live.py --policy sac --bundle deploy/<name> ...        # loads it (no training code)

The bundle (``chase.live.sac_policy.BUNDLE_FILES``): ``actor.ts`` (TorchScript deterministic actor, no normaliser
baked in), ``actor_state.pt`` (eager fallback), ``normalizer.npz`` (frozen observation statistics),
``policy.json`` (the resolved observation / feature / base / action / guard settings), ``base_knobs.yaml`` (the
base controller's tuned knobs, frozen), ``config.yaml`` (the run's config), ``selfcheck.npz`` (reference actor
outputs replayed at load time) and ``manifest.json`` (run id, checkpoint + step, git commit of the export and of
the run, the run's eval numbers from ``runs/registry.csv`` / ``summary.json``, file hashes, torch version).

After writing, the bundle is reloaded and checked against the evaluation env on a twin seed (``--verify-steps``,
identical commands expected) and its per-command latency is measured on that stream; both go into the manifest.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chase.live.sac_policy import BUNDLE_FILES, LiveSacPolicy, export_bundle, resolve_run_dir


def registry_row(run_id: str, path: Path = ROOT / "runs" / "registry.csv") -> dict | None:
    """The newest ``runs/registry.csv`` row of ``run_id`` (None if absent)."""
    if not path.exists():
        return None
    row = None
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("run_id") == run_id:
                row = r
    return row


def git_commit() -> str:
    import subprocess

    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             timeout=5, check=False).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True, timeout=5, check=False).stdout.strip()
        return (out + ("-dirty" if dirty else "")) if out else "nogit"
    except (OSError, subprocess.SubprocessError):
        return "nogit"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run dir (runs/<id>) or run id")
    ap.add_argument("--out", required=True, help="bundle directory (deploy/<name>/)")
    ap.add_argument("--ckpt", default="latest", help="checkpoint stem: latest | best")
    ap.add_argument("--profile", default=None, help="tuned base knobs of this profile (default: the training one)")
    ap.add_argument("--verify-steps", type=int, default=1000, help="twin shadow check length (0 = skip)")
    ap.add_argument("--verify-seed", type=int, default=100_000)
    ap.add_argument("--force", action="store_true", help="overwrite a non-empty --out")
    a = ap.parse_args(argv)

    rd = resolve_run_dir(a.run)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()) and not a.force:
        raise SystemExit(f"{out} is not empty (use --force)")
    meta = json.loads((rd / "meta.json").read_text()) if (rd / "meta.json").exists() else {}
    summary = json.loads((rd / "summary.json").read_text()) if (rd / "summary.json").exists() else {}
    reg = registry_row(rd.name)
    extra = {
        "git_commit_export": git_commit(), "git_commit_run": meta.get("git_commit") or (reg or {}).get("git_commit"),
        "config_hash": meta.get("config_hash") or (reg or {}).get("config_hash"),
        "registry": reg, "final_eval": summary.get("final_eval"), "base_eval_final_seed":
            summary.get("base_eval_final_seed"), "best_eval_mean": summary.get("best_eval_mean"),
    }
    export_bundle(rd, out, a.ckpt, profile=a.profile, manifest_extra=extra)
    pol = LiveSacPolicy.from_bundle(out)
    print(f"bundle {out}: run {rd.name} ckpt {a.ckpt}, {pol.spec.action_mode} on {pol.spec.base} "
          f"(knobs of {pol.spec.tuned_profile}), actor {pol.actor_kind}, self-check max |Δa| "
          f"{pol.meta.get('selfcheck_max_abs_diff', float('nan')):.2e}")
    if reg:
        print(f"registry: eval_mean {reg.get('eval_mean')} p95 {reg.get('eval_p95')} pass {reg.get('eval_pass')} "
              f"(base {reg.get('base_mean')}), status {reg.get('status')}")
    if a.verify_steps > 0:
        from chase.live.twin_check import shadow_run

        tc = pol.spec.train_cell
        sp = tc["speed"][0] if isinstance(tc["speed"], list) else tc["speed"]
        sz = tc["size"][0] if isinstance(tc["size"], list) else tc["size"]
        r = shadow_run(pol, rd, a.verify_steps, seed=a.verify_seed, profile=pol.spec.tuned_profile or tc["profile"],
                       speed=int(sp), size=float(sz), command_clock_ms=tc["command_clock_ms"], ckpt=a.ckpt)
        lat = r["latency"]
        print(f"verify: {r['n_sent']} commands sent ({r['n_withheld']} withheld) on twin seed {a.verify_seed}: "
              f"{r['n_mismatch']} differ from the eval env (max {r['max_d_px']} px)")
        print(f"latency µs per command: wall p50 {lat['command_us'].get('p50')} p99 {lat['command_us'].get('p99')}; "
              f"CPU p50 {lat['command_cpu_us'].get('p50')} p99 {lat['command_cpu_us'].get('p99')}")
        mp = out / BUNDLE_FILES["manifest"]
        m = json.loads(mp.read_text())
        m["verify"] = {k: r[k] for k in ("n_sent", "n_withheld", "n_mismatch", "max_d_px", "mismatches")}
        m["verify"].update(seed=a.verify_seed, steps=a.verify_steps)
        m["latency_us_at_export"] = lat
        mp.write_text(json.dumps(m, indent=1, default=str), encoding="utf-8")
        if r["n_mismatch"]:
            print("WARNING: the bundle's commands differ from the eval env; do not deploy before investigating")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
