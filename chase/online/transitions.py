"""n-step transition assembly in the actor + atomic npz shards for the learner.

Each control step t gives a record (s_t, a_t, r_t, s_{t+1}) once the next tick has run; its command's verdict
(verified / applied, chase/online/verify.py) arrives `window_ms` later. A transition from step t is emitted when its
verdict is known and n later records exist in the same segment (or the segment has ended: truncated horizon):

    R = sum_{k<m} gamma^k r_{t+k},   next_obs = s_{t+m},   disc = gamma^m,   done = False,   m = min(n, rest)

A segment ends whenever storing stops (hold / probe / reconnect), so returns never bridge a gap.
"""
from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from chase.online.common import atomic_write_with

MODES = ("train", "eval", "echo", "hold", "probe")
MODE_CODE = {m: i for i, m in enumerate(MODES)}


@dataclass(slots=True)
class Step:
    obs: np.ndarray
    act: np.ndarray
    rew: float
    next_obs: np.ndarray
    cmd_id: int
    t_us: int
    mode: int
    unreachable: bool
    verified: bool | None = None
    applied: bool = False


class NStepAssembler:
    def __init__(self, n: int = 5, gamma: float = 0.9, verdict_timeout_us: int = 2_000_000) -> None:
        self.n = int(n)
        self.gamma = float(gamma)
        self.verdict_timeout_us = int(verdict_timeout_us)
        self._open: deque[Step] = deque()
        self._closed: list[deque[Step]] = []
        self._by_id: dict[int, Step] = {}
        self._early: dict[int, tuple[bool, bool]] = {}  # verdicts that arrived before their step was pushed

    def push(self, step: Step) -> None:
        v = self._early.pop(step.cmd_id, None)
        if v is not None:
            step.verified, step.applied = v
        else:
            self._by_id[step.cmd_id] = step
        self._open.append(step)

    def set_verdict(self, cmd_id: int, verified: bool, applied: bool) -> None:
        st = self._by_id.pop(cmd_id, None)
        if st is None:
            self._early[cmd_id] = (bool(verified), bool(applied))
            if len(self._early) > 4096:  # verdicts of steps that are never pushed (not stored): forget
                for k in list(self._early)[:2048]:
                    del self._early[k]
            return
        st.verified, st.applied = bool(verified), bool(applied)

    def break_segment(self) -> None:
        if self._open:
            self._closed.append(self._open)
            self._open = deque()

    def _emit(self, seg: deque[Step], m: int) -> dict:
        s0 = seg[0]
        ret = 0.0
        for k in range(m):
            ret += (self.gamma ** k) * seg[k].rew
        return {"obs": s0.obs, "act": s0.act, "rew": ret, "next_obs": seg[m - 1].next_obs,
                "disc": self.gamma ** m, "verified": bool(s0.verified), "applied": s0.applied, "mode": s0.mode,
                "t_us": s0.t_us, "unreachable": s0.unreachable}

    def _drain(self, seg: deque[Step], closed: bool, t_us: int | None) -> list[dict]:
        out = []
        while seg:
            s0 = seg[0]
            if s0.verified is None:
                if t_us is not None and t_us - s0.t_us > self.verdict_timeout_us:
                    s0.verified, s0.applied = False, False
                    self._by_id.pop(s0.cmd_id, None)
                else:
                    break
            if len(seg) >= self.n:
                out.append(self._emit(seg, self.n))
            elif closed:
                out.append(self._emit(seg, len(seg)))
            else:
                break
            seg.popleft()
        return out

    def pop_ready(self, t_us: int | None = None) -> list[dict]:
        out: list[dict] = []
        for seg in self._closed:
            out.extend(self._drain(seg, True, t_us))
        self._closed = [s for s in self._closed if s]
        out.extend(self._drain(self._open, False, t_us))
        return out

    def flush(self) -> list[dict]:
        """End everything (shutdown): pending verdicts count as unverified."""
        self.break_segment()
        for seg in self._closed:
            for st in seg:
                if st.verified is None:
                    st.verified, st.applied = False, False
        self._by_id.clear()
        return self.pop_ready()

    @property
    def n_pending(self) -> int:
        return len(self._open) + sum(len(s) for s in self._closed)


class ShardWriter:
    """Collects transitions and writes them as `<prefix>_<seq>.npz` (temp file + os.replace)."""

    FIELDS = ("obs", "act", "rew", "next_obs", "disc", "verified", "applied", "mode", "t_us", "unreachable")

    def __init__(self, out_dir: str | Path, prefix: str | None = None) -> None:
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix or f"a{time.strftime('%Y%m%d%H%M%S')}_{os.getpid()}"
        self.seq = 0
        self._buf: list[dict] = []
        self.n_written = 0
        self.n_verified = 0

    def add(self, trs: list[dict]) -> None:
        self._buf.extend(trs)

    def __len__(self) -> int:
        return len(self._buf)

    def flush(self) -> Path | None:
        if not self._buf:
            return None
        b = self._buf
        arrays = {
            "obs": np.stack([t["obs"] for t in b]).astype(np.float32),
            "act": np.stack([t["act"] for t in b]).astype(np.float32),
            "rew": np.asarray([t["rew"] for t in b], np.float32),
            "next_obs": np.stack([t["next_obs"] for t in b]).astype(np.float32),
            "disc": np.asarray([t["disc"] for t in b], np.float32),
            "verified": np.asarray([t["verified"] for t in b], bool),
            "applied": np.asarray([t["applied"] for t in b], bool),
            "mode": np.asarray([t["mode"] for t in b], np.int8),
            "t_us": np.asarray([t["t_us"] for t in b], np.int64),
            "unreachable": np.asarray([t["unreachable"] for t in b], bool),
        }
        path = self.dir / f"{self.prefix}_{self.seq:07d}.npz"
        atomic_write_with(path, lambda f: np.savez_compressed(f, **arrays))
        self.seq += 1
        self.n_written += len(b)
        self.n_verified += int(arrays["verified"].sum())
        self._buf = []
        return path


def load_shard(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
