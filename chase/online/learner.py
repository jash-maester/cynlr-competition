"""LEARNER process of the online SAC agent.

    uv run python -m chase.online.learner --run-dir runs/online/<run>      (normally started by scripts/online_run.py)

Ingests the actor's transition shards (runs/online/<run>/shards/*.npz; moved to shards/ingested/ afterwards, kept up
to the replay capacity so a restarted learner can refill its buffer) into a 1M replay, and once >= 5k VERIFIED
transitions are stored runs SAC updates (chase/rl/sac.py) on verified transitions only (all transitions while fewer
than `verified_min` are verified), at most `utd` updates per ingested transition. Observations are normalised with
running statistics (frozen after `norm_freeze_after` transitions) that are published with the actor weights every
10 s (weights.pt, atomic). Checkpoints every 15 min (ckpt/latest.pt + ckpt/ckpt_<updates>.pt, resumed on restart);
learner_metrics.csv every 30 s; learner_status.json.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

from chase.online.common import (
    CsvAppender,
    EventLog,
    atomic_write_json,
    atomic_write_with,
    load_config,
    mask,
    stop_requested,
)
from chase.online.policy import make_agent, publish_weights
from chase.online.state import StateBuilder
from chase.online.transitions import load_shard
from chase.platform_timing import tune_process
from chase.rl.normalizer import RunningNormalizer


class OnlineReplay:
    """Ring buffer of finished n-step transitions with `verified` and `unreachable` tags per row.

    `unreachable` rows are those where the ideal blue lay outside the app's command box: every action misses there,
    so they say little about the offset that works. `sample_idx(..., reach_frac=f)` draws a share f of each batch
    from verified reachable rows (while at least `reach_min` exist), the rest as before."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int = 2, seed: int = 0) -> None:
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros((capacity, act_dim), np.float32)
        self.rew = np.zeros(capacity, np.float32)
        self.disc = np.zeros(capacity, np.float32)
        self.verified = np.zeros(capacity, bool)
        self.reach_ok = np.zeros(capacity, bool)  # verified and reachable
        self.ptr = 0
        self.size = 0
        self.n_verified = 0
        self.n_reach_ok = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def add(self, d: dict[str, np.ndarray]) -> int:
        n = int(d["obs"].shape[0])
        if n == 0:
            return 0
        if n > self.capacity:
            d = {k: v[-self.capacity:] for k, v in d.items()}
            n = self.capacity
        idx = (self.ptr + np.arange(n)) % self.capacity
        live = idx[idx < self.size]
        self.n_verified -= int(self.verified[live].sum())
        self.n_reach_ok -= int(self.reach_ok[live].sum())
        self.obs[idx] = d["obs"]
        self.next_obs[idx] = d["next_obs"]
        self.act[idx] = d["act"]
        self.rew[idx] = d["rew"]
        self.disc[idx] = d["disc"]
        self.verified[idx] = d["verified"]
        unreach = np.asarray(d.get("unreachable", np.zeros(n, bool)), bool)
        self.reach_ok[idx] = np.asarray(d["verified"], bool) & ~unreach
        self.n_verified += int(np.asarray(d["verified"], bool).sum())
        self.n_reach_ok += int(self.reach_ok[idx].sum())
        self.ptr = int((self.ptr + n) % self.capacity)
        self.size = int(min(self.size + n, self.capacity))
        return n

    def _sample_masked(self, batch: int, mask: np.ndarray, count: int) -> np.ndarray:
        """`batch` uniform rows among those with mask set (rejection sampling on the live range)."""
        frac = count / self.size
        out: list[np.ndarray] = []
        got = 0
        for _ in range(64):
            k = int(min(max(batch * 1.3 / max(frac, 1e-3), batch), 1000 * batch))
            cand = self.rng.integers(0, self.size, size=k)
            cand = cand[mask[cand]]
            out.append(cand)
            got += cand.size
            if got >= batch:
                break
        idx = np.concatenate(out)[:batch]
        if idx.size < batch:  # pathological: pad with any rows
            idx = np.concatenate([idx, self.rng.integers(0, self.size, size=batch - idx.size)])
        return idx

    def sample_idx(self, batch: int, verified_only: bool, reach_frac: float = 0.0, reach_min: int = 1000) -> np.ndarray:
        if self.size == 0:
            raise RuntimeError("empty replay")
        n_reach = int(round(batch * reach_frac)) if reach_frac > 0 and self.n_reach_ok >= reach_min else 0
        rest = batch - n_reach
        parts = []
        if n_reach:
            parts.append(self._sample_masked(n_reach, self.reach_ok, self.n_reach_ok))
        if rest:
            if not verified_only or self.n_verified == 0:
                parts.append(self.rng.integers(0, self.size, size=rest))
            else:
                parts.append(self._sample_masked(rest, self.verified, self.n_verified))
        return np.concatenate(parts)

    def batch(self, idx: np.ndarray) -> dict[str, np.ndarray]:
        return {"obs": self.obs[idx], "act": self.act[idx], "rew": self.rew[idx], "next_obs": self.next_obs[idx],
                "disc": self.disc[idx]}


def obs_dim_from_config(cfg: dict) -> int:
    st, app = cfg["state"], cfg["app"]
    return StateBuilder(app["size"], app["speed"], st["scale_px"], st["k_snapshots"], st["m_commands"],
                        st["flag_history"], st.get("box_features", True),
                        adapt_features=st.get("adapt_features", False)).obs_dim


class Learner:
    def __init__(self, cfg: dict, run_dir: str | Path, seconds: float | None = None) -> None:
        import torch

        self.torch = torch
        self.cfg = cfg
        self.lc = cfg["learner"]
        self.run_dir = Path(run_dir)
        self.seconds = seconds
        self.shard_dir = self.run_dir / "shards"
        self.ing_dir = self.shard_dir / "ingested"
        self.bad_dir = self.shard_dir / "bad"
        self.ckpt_dir = self.run_dir / "ckpt"
        for d in (self.shard_dir, self.ing_dir, self.ckpt_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.ev = EventLog(self.run_dir / "learner_events.jsonl")
        self.obs_dim = obs_dim_from_config(cfg)
        self.agent = make_agent(self.obs_dim, cfg["sac"], int(self.lc.get("seed", 0)))
        self.norm = RunningNormalizer((self.obs_dim,), clip=float(self.lc["obs_norm_clip"]))
        self.replay = OnlineReplay(int(self.lc["capacity"]), self.obs_dim, 2, int(self.lc.get("seed", 0)))
        self.version = 0
        self.n_ingested = 0
        self.n_shards = 0
        self.learn_start_ingested: int | None = None
        self.updates_since_start = 0
        self.ingested_files: list[tuple[str, int]] = []  # (name in ingested/, n) oldest first
        self._fail_counts: dict[str, int] = defaultdict(int)
        self.metrics = CsvAppender(self.run_dir / "learner_metrics.csv")
        self._acc: dict[str, float] = defaultdict(float)
        self._acc_n = 0
        self.t0 = time.monotonic()
        self._t_pub = self._t_ckpt = self._t_met = self._t_stop = 0.0
        self._last_pub_updates = -1
        self._upd_at_met = 0
        self._stop = False
        self.n_exceptions = 0

    # ------------------------------------------------------------------------------------ persistence
    def resume(self) -> bool:
        """Load ckpt/latest.pt; failing that, `learner.init_from` (a warm start, e.g. from offline training)."""
        p = self.ckpt_dir / "latest.pt"
        if not p.exists():
            init = self.lc.get("init_from")
            if not init or not Path(init).exists():
                return False
            p = Path(init)
        try:
            extra = self.agent.load(p)
        except Exception as e:  # noqa: BLE001
            self.ev("resume_failed", error=f"{type(e).__name__}: {e}")
            return False
        if extra.get("normalizer"):
            self.norm.load_state_dict(extra["normalizer"])
        own = p.parent == self.ckpt_dir
        self.version = int(extra.get("version", 0)) if own else 0
        self.n_ingested = int(extra.get("n_ingested", 0)) if own else 0
        self.ev("resumed", updates=self.agent.n_updates, version=self.version, ingested=self.n_ingested,
                source=str(p))
        return True

    def reingest(self) -> None:
        files = sorted(self.ing_dir.glob("*.npz"))
        total = 0
        keep: list[tuple[Path, dict]] = []
        for f in reversed(files):  # newest first, up to capacity
            if total >= self.replay.capacity:
                break
            try:
                d = load_shard(f)
            except Exception as e:  # noqa: BLE001
                self.ev("reingest_skip", file=f.name, error=f"{type(e).__name__}: {e}")
                continue
            keep.append((f, d))
            total += int(d["obs"].shape[0])
        for f, d in reversed(keep):
            self.replay.add(d)
            self.ingested_files.append((f.name, int(d["obs"].shape[0])))
        if keep:
            self.ev("reingested", files=len(keep), transitions=len(self.replay), verified=self.replay.n_verified)

    def checkpoint(self) -> None:
        extra = {"normalizer": self.norm.state_dict(), "version": self.version, "n_ingested": self.n_ingested,
                 "obs_dim": self.obs_dim, "wall": time.strftime("%Y-%m-%dT%H:%M:%S")}
        payload = {"agent": self.agent.state_dict(), "extra": extra}
        latest = self.ckpt_dir / "latest.pt"
        atomic_write_with(latest, lambda f: self.torch.save(payload, f))
        named = self.ckpt_dir / f"ckpt_{self.agent.n_updates:09d}.pt"
        shutil.copyfile(latest, named)
        olds = sorted(self.ckpt_dir.glob("ckpt_*.pt"))
        for o in olds[: max(0, len(olds) - int(self.lc["keep_checkpoints"]))]:
            try:
                o.unlink()
            except OSError:
                pass
        self.ev("checkpoint", updates=self.agent.n_updates, path=named.name)

    def publish(self) -> None:
        self.version += 1
        publish_weights(self.run_dir / "weights.pt", self.agent, self.norm, self.version,
                        {"init_log_std": float(self.cfg["sac"].get("init_log_std", 0.0))})
        self._last_pub_updates = self.agent.n_updates

    # ------------------------------------------------------------------------------------ ingestion
    def ingest(self) -> int:
        n_new = 0
        for f in sorted(self.shard_dir.glob("*.npz")):
            try:
                d = load_shard(f)
            except Exception as e:  # noqa: BLE001 - locked or damaged: retry a few times, then set aside
                self._fail_counts[f.name] += 1
                if self._fail_counts[f.name] >= 5:
                    self.bad_dir.mkdir(exist_ok=True)
                    try:
                        os.replace(f, self.bad_dir / f.name)
                    except OSError:
                        pass
                    self.ev("bad_shard", file=f.name, error=f"{type(e).__name__}: {e}")
                continue
            if d["obs"].ndim != 2 or d["obs"].shape[1] != self.obs_dim:
                self.ev("shard_dim_mismatch", file=f.name, shape=list(d["obs"].shape), expected=self.obs_dim)
                self.bad_dir.mkdir(exist_ok=True)
                try:
                    os.replace(f, self.bad_dir / f.name)
                except OSError:
                    pass
                continue
            n = self.replay.add(d)
            if not self.norm.frozen:
                self.norm.update(d["obs"])
                lim = int(self.lc.get("norm_freeze_after", 0) or 0)
                if lim and self.norm.count >= lim:
                    self.norm.freeze()
                    self.ev("normalizer_frozen", count=self.norm.count)
            self.n_ingested += n
            self.n_shards += 1
            n_new += n
            try:
                os.replace(f, self.ing_dir / f.name)
                self.ingested_files.append((f.name, n))
            except OSError:
                try:
                    f.unlink()
                except OSError:
                    pass
        self._prune()
        return n_new

    def _prune(self) -> None:
        total = sum(n for _, n in self.ingested_files)
        budget = int(self.replay.capacity * 1.1)
        while self.ingested_files and total > budget:
            name, n = self.ingested_files.pop(0)
            total -= n
            try:
                (self.ing_dir / name).unlink()
            except OSError:
                pass

    # ------------------------------------------------------------------------------------ updates
    def _learning_ready(self) -> bool:
        return self.replay.n_verified >= int(self.lc["start_after_verified"])

    def update_chunk(self) -> int:
        if not self._learning_ready():
            return 0
        if self.learn_start_ingested is None:
            self.learn_start_ingested = self.n_ingested
            self.ev("learning_started", buffer=len(self.replay), verified=self.replay.n_verified)
        budget = float(self.lc["utd"]) * (self.n_ingested - self.learn_start_ingested) - self.updates_since_start
        k = int(min(int(self.lc["updates_per_chunk"]), budget))
        if k <= 0:
            return 0
        torch = self.torch
        verified_only = self.replay.n_verified >= int(self.lc["verified_min"])
        bs = int(self.lc["batch_size"])
        for _ in range(k):
            idx = self.replay.sample_idx(bs, verified_only, float(self.lc.get("reach_frac", 0.0)),
                                         int(self.lc.get("reach_min", 1000)))
            b = self.replay.batch(idx)
            batch = {
                "obs": torch.as_tensor(self.norm.normalize(b["obs"])),
                "next_obs": torch.as_tensor(self.norm.normalize(b["next_obs"])),
                "act": torch.as_tensor(b["act"]),
                "rew": torch.as_tensor(b["rew"]),
                "disc": torch.as_tensor(b["disc"]),
                "done": torch.zeros(bs),
            }
            info = self.agent.update(batch)
            for kk, v in info.items():
                self._acc[kk] += v
            self._acc_n += 1
        self.updates_since_start += k
        self._sampling = "verified" if verified_only else "all"
        return k

    # ------------------------------------------------------------------------------------ reporting
    def write_metrics(self) -> None:
        now = time.monotonic()
        dt = max(now - (self._t_met or self.t0), 1e-6)
        n = max(self._acc_n, 1)
        row = {
            "wall": time.strftime("%Y-%m-%dT%H:%M:%S"), "elapsed_s": round(now - self.t0, 1),
            "updates": self.agent.n_updates, "updates_per_s": (self.agent.n_updates - self._upd_at_met) / dt,
            "buffer": len(self.replay), "buffer_verified": self.replay.n_verified,
            "buffer_reach_verified": self.replay.n_reach_ok,
            "verified_frac": self.replay.n_verified / max(len(self.replay), 1), "ingested": self.n_ingested,
            "shards": self.n_shards, "version": self.version, "sampling": getattr(self, "_sampling", "none"),
            "critic_loss": self._acc["critic_loss"] / n if self._acc_n else float("nan"),
            "actor_loss": self._acc["actor_loss"] / n if self._acc_n else float("nan"),
            "alpha": self.agent.alpha, "entropy": self._acc["entropy"] / n if self._acc_n else float("nan"),
            "q1_mean": self._acc["q1_mean"] / n if self._acc_n else float("nan"),
            "q_target_mean": self._acc["q_target_mean"] / n if self._acc_n else float("nan"),
            "norm_count": self.norm.count, "norm_frozen": int(self.norm.frozen), "exceptions": self.n_exceptions,
        }
        self.metrics.append(row)
        self.last_metrics = row
        self._acc = defaultdict(float)
        self._acc_n = 0
        self._upd_at_met = self.agent.n_updates
        self._t_met = now
        atomic_write_json(self.run_dir / "learner_status.json",
                          {"pid": os.getpid(), **row, "learning": self.learn_start_ingested is not None})

    def _should_stop(self) -> bool:
        if self.seconds is not None and time.monotonic() - self.t0 >= self.seconds:
            return True
        now = time.monotonic()
        if now - self._t_stop >= 0.5:
            self._t_stop = now
            self._stop = stop_requested(self.run_dir)
        return self._stop

    # ------------------------------------------------------------------------------------ main loop
    def run(self) -> int:
        lc = self.lc
        tuned = tune_process(lc.get("priority"), mask(lc.get("affinity")))
        self.torch.set_num_threads(int(lc["torch_threads"]))
        resumed = self.resume()
        if lc.get("reingest_on_restart", True):
            self.reingest()
        if resumed:
            self.publish()
        self.ev("learner_start", pid=os.getpid(), obs_dim=self.obs_dim, tuned=tuned, resumed=resumed,
                buffer=len(self.replay))
        self._t_pub = self._t_ckpt = time.monotonic()
        self.write_metrics()
        try:
            while not self._should_stop():
                try:
                    n_new = self.ingest()
                    k = self.update_chunk()
                    now = time.monotonic()
                    if (now - self._t_pub >= lc["publish_every_s"] and self.agent.n_updates > 0
                            and self.agent.n_updates != self._last_pub_updates):
                        self._t_pub = now
                        self.publish()
                    if now - self._t_ckpt >= lc["checkpoint_every_s"] and self.agent.n_updates > 0:
                        self._t_ckpt = now
                        self.checkpoint()
                    if now - self._t_met >= lc["metrics_every_s"]:
                        self.write_metrics()
                    if k == 0 and n_new == 0:
                        time.sleep(0.05)
                except Exception as e:  # noqa: BLE001
                    self.n_exceptions += 1
                    self.ev("exception", error=f"{type(e).__name__}: {e}", tb=traceback.format_exc(limit=6))
                    time.sleep(1.0)
        except KeyboardInterrupt:
            self.ev("interrupted")
        finally:
            try:
                if self.agent.n_updates > 0:
                    self.publish()
                    self.checkpoint()
                self.write_metrics()
            except Exception as e:  # noqa: BLE001
                self.ev("shutdown_error", error=f"{type(e).__name__}: {e}")
            self.ev("learner_stop", updates=self.agent.n_updates, ingested=self.n_ingested)
        return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="online SAC learner")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seconds", type=float, default=None)
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)
    cfg_path = a.config or (run_dir / "config.yaml" if (run_dir / "config.yaml").exists() else None)
    return Learner(load_config(cfg_path), run_dir, a.seconds).run()


if __name__ == "__main__":
    sys.exit(main())
