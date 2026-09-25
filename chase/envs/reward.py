"""Rewards with credit alignment (design item 5).

Per scored UI tick the twin gives the flag and the true per-axis centre differences (dx, dy); the per-tick
reward is ``r_tick = -1[flag] - lam * ((dx / 2T)^2 + (dy / 2T)^2)``.  The reward of the command sent at env
step t is the mean of ``r_tick`` over the ticks during which that command was the blue position (from its
application until the next 'P' command was applied).  It is known only once a later command has been applied
(~8-14 steps later), so :class:`RewardAligner` accumulates and emits ``(env, step_id, reward, n_ticks)``
tuples when they are final.

Never-active commands (superseded before any tick was scored with them, or dropped on the wire) get the
reward of the next command that *was* scored, with ``n_ticks = 0`` as the ``never_active`` flag.  Steps whose
'P' the client-side in-flight guard withheld (``ChaseEnv`` ``inflight_guard``) are registered against the last
command actually sent (``register(..., withheld=mask)``): they inherit the reward of that command once it is
final (or, if it was never active itself, of the next scored one), again with ``n_ticks = 0``.

Window-aware shaping (``ChaseEnv`` ``shaping_in_window: false``; default true = unchanged): ``lam_scale`` (per env,
default 1) multiplies ``lam`` for the ticks processed in the next ``update``; the env sets it to 0 while its base
controller reports ``jpf_in_window``, so only the ``-1[flag]`` term is paid there (active sensing study §3: the
off-centre term discourages probing inside the junction window).

:func:`proxy_reward` is the immediate stand-in returned by ``env.step`` (current packet flags and |diff|);
:class:`PathStats` turns the same tick records into the app's per-path Error % (flagged ticks / ticks).
"""
from __future__ import annotations

from collections import deque

import numpy as np

__all__ = ["PathStats", "RewardAligner", "proxy_reward", "tick_reward"]


def tick_reward(flag, dx, dy, two_t, lam: float) -> np.ndarray:
    """Per-tick reward from the true centre differences (float64)."""
    d2 = (np.asarray(dx, np.float64) / two_t) ** 2 + (np.asarray(dy, np.float64) / two_t) ** 2
    return -np.asarray(flag, np.float64) - lam * d2


def proxy_reward(ex, ey, diff, sg, sb: int, two_t, lam: float) -> np.ndarray:
    """Immediate proxy: ``-1[ex | ey] - lam * (|f8|' ^2 + |f9|' ^2) / (2T)^2`` where ``|f|' = |f| - |Sg - Sb|``
    removes the known top-left offset between a perfectly placed blue and the (stale) green (float32, [B])."""
    diff = np.asarray(diff, np.float64)
    off = np.abs(np.asarray(sg, np.float64) - sb)[:, None]
    e = (diff - off) / np.asarray(two_t, np.float64)[:, None]
    r = -(np.asarray(ex, bool) | np.asarray(ey, bool)).astype(np.float64) - lam * (e * e).sum(axis=1)
    return r.astype(np.float32)


class RewardAligner:
    """Accumulates per-tick ground truth per active command and finalises step rewards.

    ``register(seq, step_id, snap_tick, withheld)`` after every step (``seq`` = the command sent in this step,
    or for a withheld step the last command sent before it); ``update(tick_chunks, apply_chunks)`` after every
    packet.  Chunks must be passed in the order the twin produced them (time order per env).
    """

    def __init__(self, B: int, lam: float, two_t) -> None:
        self.B = int(B)
        self.lam = float(lam)
        self.two_t = np.asarray(two_t, np.float64)
        self.lam_scale = np.ones(self.B)  # per-env multiplier of lam for the ticks of the next update()
        self.acc_seq = np.full(self.B, -1, np.int64)
        self.acc_sum = np.zeros(self.B)
        self.acc_n = np.zeros(self.B, np.int64)
        # (seq, step, snap, withheld): withheld steps sit right after the entry of the command they inherit from
        self.pending: list[deque[tuple[int, int, int, bool]]] = [deque() for _ in range(self.B)]
        self.apply_tick: list[dict[int, int]] = [{} for _ in range(self.B)]
        self.last_d_true = np.full(self.B, np.nan)
        self.n_finalised = 0
        self.n_never_active = 0
        self.n_withheld = 0

    def register(self, seq, step_id, snap_tick, withheld=None) -> None:
        seq = np.asarray(seq, np.int64)
        step_id = np.asarray(step_id, np.int64)
        snap_tick = np.asarray(snap_tick, np.int64)
        wh = np.zeros(self.B, bool) if withheld is None else np.asarray(withheld, bool).reshape(self.B)
        for b in range(self.B):
            if seq[b] >= 0:
                self.pending[b].append((int(seq[b]), int(step_id[b]), int(snap_tick[b]), bool(wh[b])))

    def _close(self, e: np.ndarray, out: list[tuple[int, int, float, int]]) -> None:
        """Finalise the accumulators of envs ``e`` (all with acc_seq >= 0 and acc_n > 0)."""
        for b, seq, s, n in zip(e.tolist(), self.acc_seq[e].tolist(), self.acc_sum[e].tolist(),
                                self.acc_n[e].tolist()):
            r = s / n
            pend = self.pending[b]
            while pend and pend[0][0] < seq:  # never active: inherit the reward of this (scored) command
                _, step, _, wh = pend.popleft()
                out.append((b, step, r, 0))
                if wh:
                    self.n_withheld += 1
                else:
                    self.n_never_active += 1
            if pend and pend[0][0] == seq and not pend[0][3]:
                _, step, snap, _ = pend.popleft()
                out.append((b, step, r, n))
                at = self.apply_tick[b].pop(seq, None)
                if at is not None:
                    self.last_d_true[b] = float(at - snap)
                self.n_finalised += 1
            while pend and pend[0][0] == seq:  # withheld steps while this command was the last one sent
                _, step, _, _ = pend.popleft()
                out.append((b, step, r, 0))
                self.n_withheld += 1
            # drop stale apply ticks of skipped seqs
            for k in [k for k in self.apply_tick[b] if k < seq]:
                del self.apply_tick[b][k]

    def update(self, tick_chunks, apply_chunks) -> list[tuple[int, int, float, int]]:
        for a in apply_chunks:
            for b, seq, tg in zip(a["env"].tolist(), a["seq"].tolist(), a["tick_global"].tolist()):
                self.apply_tick[b][seq] = tg
        out: list[tuple[int, int, float, int]] = []
        for c in tick_chunks:
            e = c["env"]
            s = c["seq"]
            valid = s >= 0
            if not valid.any():
                continue
            e, s, c = e[valid], s[valid], c[valid]
            cur = self.acc_seq[e]
            chg = s != cur
            close = chg & (cur >= 0)
            if close.any():
                self._close(e[close], out)
            if chg.any():
                ec = e[chg]
                self.acc_seq[ec] = s[chg]
                self.acc_sum[ec] = 0.0
                self.acc_n[ec] = 0
            r = tick_reward(c["flag"], c["dx"], c["dy"], self.two_t[e], self.lam * self.lam_scale[e])
            self.acc_sum[e] += r
            self.acc_n[e] += 1
        return out

    @property
    def n_pending(self) -> int:
        return sum(len(p) for p in self.pending)


class PathStats:
    """Per-path Error % = 100 * flagged ticks / ticks, emitted when the next path's first tick is seen."""

    def __init__(self, B: int) -> None:
        self.B = int(B)
        self.pid = np.full(self.B, -1, np.int64)
        self.err = np.zeros(self.B, np.int64)
        self.n = np.zeros(self.B, np.int64)

    def update(self, tick_chunks) -> list[tuple[int, int, float, int]]:
        out: list[tuple[int, int, float, int]] = []
        for c in tick_chunks:
            e = c["env"]
            pid = c["path_id"]
            chg = pid != self.pid[e]
            done = chg & (self.n[e] > 0)
            if done.any():
                ed = e[done]
                for b, p, k, n in zip(ed.tolist(), self.pid[ed].tolist(), self.err[ed].tolist(), self.n[ed].tolist()):
                    out.append((b, p, 100.0 * k / n, n))
            if chg.any():
                ec = e[chg]
                self.pid[ec] = pid[chg]
                self.err[ec] = 0
                self.n[ec] = 0
            self.err[e] += c["flag"]
            self.n[e] += 1
        return out

    def current_error_pct(self) -> np.ndarray:
        return 100.0 * self.err / np.maximum(self.n, 1)
