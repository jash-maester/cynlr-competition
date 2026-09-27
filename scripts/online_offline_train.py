"""Offline SAC on the transition shards logged by the online actor; writes a warm-start checkpoint.

    uv run python scripts/online_offline_train.py --shards data/online/overnight2/ingested \
        --updates 200000 --reach-frac 0.5 --out runs/offline/ov2/offline.pt --set sac.hidden=[128,128]

The replay, normaliser, n-step targets and batch construction are the online learner's own (chase/online/learner.py),
so the checkpoint loads there unchanged (`learner.init_from`). The newest `--holdout` share of shards (by name, i.e.
by time) is kept out of training and used for the checks printed every `--eval-every` updates, all on held-out
verified *reachable* transitions (the ideal blue inside the command box):

* a_pi_px: mean |pi(s)| offset in px (0 = echo + size offset).
* dq_pi_vs_echo: mean over states of min-Q(s, pi(s)) - min-Q(s, 0). > 0: the critic prefers the policy to echo.
* matched returns: mean logged n-step return of transitions whose logged action lies within `--match-px` of pi(s),
  against those within `--match-px` of 0 (echo-like). This uses only logged outcomes, no critic: a rough off-policy
  check that the policy's offsets were the ones that paid off when the actor happened to try them.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chase.online.common import load_config, parse_overrides  # noqa: E402
from chase.online.learner import OnlineReplay, obs_dim_from_config  # noqa: E402
from chase.online.policy import make_agent  # noqa: E402
from chase.online.transitions import load_shard  # noqa: E402
from chase.rl.normalizer import RunningNormalizer  # noqa: E402


def load_all(dirs: list[str], obs_dim: int) -> list[dict[str, np.ndarray]]:
    files = sorted(f for d in dirs for f in Path(d).glob("*.npz"))
    out = []
    for f in files:
        try:
            d = load_shard(f)
        except Exception as e:  # noqa: BLE001
            print(f"skip {f.name}: {type(e).__name__}: {e}")
            continue
        if d["obs"].ndim == 2 and d["obs"].shape[1] == obs_dim and d["obs"].shape[0]:
            out.append(d)
    return out


def cat(shards: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = set.intersection(*(set(s) for s in shards))
    return {k: np.concatenate([s[k] for s in shards]) for k in keys}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shards", nargs="+", required=True, help="directories of *.npz transition shards")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--updates", type=int, default=200_000)
    ap.add_argument("--reach-frac", type=float, default=0.5)
    ap.add_argument("--reach-min", type=int, default=100)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=20_000)
    ap.add_argument("--match-px", type=float, default=10.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch

    torch.set_num_threads(a.threads)
    cfg = load_config(a.config, parse_overrides(a.set))
    obs_dim = obs_dim_from_config(cfg)
    a_max = float(cfg["action"]["a_max_px"])
    bs = int(a.batch or cfg["learner"]["batch_size"])

    shards = load_all(a.shards, obs_dim)
    if not shards:
        print("no shards")
        return 1
    n_hold = max(1, int(round(len(shards) * a.holdout)))
    train, hold = cat(shards[:-n_hold]), cat(shards[-n_hold:])
    n_tr = train["obs"].shape[0]
    print(f"shards {len(shards)} (holdout {n_hold}); train {n_tr} transitions, "
          f"{int(train['verified'].sum())} verified, "
          f"{int((train['verified'] & ~train['unreachable']).sum())} verified reachable")

    replay = OnlineReplay(n_tr, obs_dim, 2, a.seed)
    replay.add(train)
    norm = RunningNormalizer((obs_dim,), clip=float(cfg["learner"]["obs_norm_clip"]))
    norm.update(train["obs"])
    norm.freeze()  # the online learner freezes it after norm_freeze_after transitions anyway
    agent = make_agent(obs_dim, cfg["sac"], a.seed)

    hm = ~hold["unreachable"]  # verified reachable rows are rare in lagging-app data; checks use all reachable rows
    h_obs = torch.as_tensor(norm.normalize(hold["obs"][hm]))
    h_act, h_rew = hold["act"][hm], hold["rew"][hm]
    print(f"holdout: {int(hm.sum())} reachable transitions ({int((hm & hold['verified']).sum())} verified)")

    def check() -> dict:
        with torch.no_grad():
            pi, _ = agent.actor.sample(h_obs, deterministic=True, with_logprob=False)
            q_pi = torch.min(*agent.critic(h_obs, pi))
            q_0 = torch.min(*agent.critic(h_obs, torch.zeros_like(pi)))
        pi = pi.numpy()
        d_pi = np.linalg.norm(h_act - pi, axis=1) * a_max
        d_0 = np.linalg.norm(h_act, axis=1) * a_max
        near_pi, near_0 = d_pi < a.match_px, d_0 < a.match_px
        return {"a_pi_px": round(float(np.linalg.norm(pi, axis=1).mean() * a_max), 2),
                "dq_pi_vs_echo": round(float((q_pi - q_0).mean()), 4),
                "ret_near_pi": round(float(h_rew[near_pi].mean()), 4) if near_pi.any() else None,
                "n_near_pi": int(near_pi.sum()),
                "ret_near_echo": round(float(h_rew[near_0].mean()), 4) if near_0.any() else None,
                "n_near_echo": int(near_0.sum())}

    log = []
    t0 = time.perf_counter()
    acc: dict[str, float] = {}
    for u in range(1, a.updates + 1):
        idx = replay.sample_idx(bs, True, a.reach_frac, a.reach_min)
        b = replay.batch(idx)
        info = agent.update({"obs": torch.as_tensor(norm.normalize(b["obs"])),
                             "next_obs": torch.as_tensor(norm.normalize(b["next_obs"])),
                             "act": torch.as_tensor(b["act"]), "rew": torch.as_tensor(b["rew"]),
                             "disc": torch.as_tensor(b["disc"]), "done": torch.zeros(bs)})
        for k, v in info.items():
            acc[k] = acc.get(k, 0.0) + v
        if u % a.eval_every == 0 or u == a.updates:
            row = {"updates": u, "s": round(time.perf_counter() - t0, 1),
                   **{k: round(v / a.eval_every, 4) for k, v in acc.items() if k in ("critic_loss", "alpha", "q1_mean")},
                   **check()}
            acc = {}
            log.append(row)
            print(json.dumps(row), flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    extra = {"normalizer": norm.state_dict(), "version": 0, "n_ingested": 0, "obs_dim": obs_dim,
             "offline": {"shards": len(shards), "train": n_tr, "reach_frac": a.reach_frac, "log": log},
             "wall": time.strftime("%Y-%m-%dT%H:%M:%S")}
    torch.save({"agent": agent.state_dict(), "extra": extra}, out)
    (out.with_suffix(".json")).write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
