"""ObsBuilder: a scale-free observation vector from the packet stream alone (design item 3).

Everything the policy sees is derived from what a real client can see — the 20-byte packets and its own
commands — and is normalised by quantities it estimates itself:

* ``v_ref``  px per *distinct green snapshot*: running median of the distance between consecutive distinct
  snapshots (window 16, floor 1 px);
* ``isi_ms`` mean interval between distinct snapshots, ``pkt_ms`` mean packet interval (same window);
* ``2T`` and ``Sg`` from the speed / size the env configured itself via 'C' (never read from the twin);
* the pane size from the running maximum of observed greens (+ inset, floor 800 x 600).

A green change is accepted as a new *distinct snapshot* only if it arrives >= ``min_isi_ms`` (28 ms) after the
previous one: the app refreshes its snapshot every >= 30 ms (SPEC section 5, all profiles) and arrival jitter is
sub-millisecond, so anything faster is per-packet noise on the same snapshot.  A junction is declared on a snapshot jump > ``jump_factor`` * v_ref or a turn
sharper than ``turn_cos`` (cos < 0.5, i.e. > 60 degrees; the plan's "velocity reversal" widened after
measuring hit rates - see NOTES_env.md).

Layout (``feature_names()`` lists it): K x (dx, dy, age) snapshots newest-first relative to the newest one,
3 timing scalars, M x (dx, dy, age) commands relative to the newest green, (ex, ey, flag fraction),
|diff|/(2T) x 2, (2T/50, Sg/56, (Sg-20)/56), absolute green / pane estimate, steps since a detected junction
/ 100, then ``extra_features(state)`` if given.  Ages are in units of 100 ms (packet interval: 10 ms).
Bytes 8-15 are auto-detected as |diff| or blue position with the same voting rule as ``TcpBackend``.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["EnvState", "ObsBuilder"]

US_PER_MS = 1000.0
US_PER_100MS = 100_000.0
US_PER_10MS = 10_000.0


@dataclass
class EnvState:
    """Everything a base-function / extra-feature hook or a policy may need, all per env (length B)."""

    t_now: np.ndarray       # int64: client time of the observation (newest packet arrival, or the command-clock slot)
    t_send: np.ndarray      # int64: planned send time of the next command (t_now + client compute)
    green: np.ndarray       # int32 (B, 2): newest distinct snapshot green (top-left)
    v_ref: np.ndarray       # float64: px per snapshot
    isi_ms: np.ndarray      # float64: mean inter-snapshot interval (ms)
    pkt_ms: np.ndarray      # float64: mean packet interval (ms)
    sg: np.ndarray          # int32: green button size (from the configured size)
    two_t: np.ndarray       # float64: 2T, the half-width of the box on Pb (from configured speed/size)
    speed: np.ndarray       # int32
    size: np.ndarray        # float64
    prev_cmd: np.ndarray    # int32 (B, 2): last command sent (green if none yet)
    has_cmd: np.ndarray     # bool: a command has been sent
    diff: np.ndarray        # int32 (B, 2): |green - blue| as the packet reports it (converted if blue_pos mode)
    ex: np.ndarray          # bool
    ey: np.ndarray          # bool
    steps_since_junction: np.ndarray  # int64
    backend: Any = None     # the env's backend (ground truth for oracle-style base functions)


class ObsBuilder:
    """Per-env ring buffers + feature extraction, vectorised over B envs (newest entry at index 0)."""

    def __init__(
        self,
        B: int,
        K: int = 8,
        M: int = 6,
        *,
        window: int = 16,
        flag_window: int = 10,
        extra_features: Callable[[EnvState], np.ndarray] | None = None,
        extra_dim: int = 0,
        nominal_isi_ms: float = 36.0,
        nominal_pkt_ms: float = 6.5,
        pane_floor: tuple[int, int] = (800, 600),
        inset: int = 28,
        jump_factor: float = 4.0,
        turn_cos: float = 0.5,
        min_isi_ms: float = 28.0,
        junction_clip: int = 100,
        detect_votes: int = 4,
        clip: float = 100.0,
    ) -> None:
        self.B, self.K, self.M = int(B), int(K), int(M)
        self.W = int(window)
        self.FW = int(flag_window)
        self.extra_features = extra_features
        self.extra_dim = int(extra_dim)
        self.nominal_isi_ms = float(nominal_isi_ms)
        self.nominal_pkt_ms = float(nominal_pkt_ms)
        self.pane_floor = (int(pane_floor[0]), int(pane_floor[1]))
        self.inset = int(inset)
        self.jump_factor = float(jump_factor)
        self.turn_cos = float(turn_cos)
        self.min_isi_us = float(min_isi_ms) * US_PER_MS
        self.junction_clip = int(junction_clip)
        self.detect_votes = int(detect_votes)
        self.clip = float(clip)
        self.base_dim = 3 * self.K + 3 + 3 * self.M + 3 + 2 + 3 + 2 + 1
        self.obs_dim = self.base_dim + self.extra_dim
        self.reset()

    # ------------------------------------------------------------------------------------------ state
    def reset(self) -> None:
        B, K, M, W = self.B, self.K, self.M, self.W
        self.snap_xy = np.zeros((B, K, 2), np.int32)
        self.snap_t = np.zeros((B, K), np.int64)
        self.n_snap = np.zeros(B, np.int64)
        self.dring = np.full((B, W), np.nan)
        self.iring = np.full((B, W), np.nan)
        self.pring = np.full((B, W), np.nan)
        self.v_ref = np.ones(B)
        self.isi_ms = np.full(B, self.nominal_isi_ms)
        self.pkt_ms = np.full(B, self.nominal_pkt_ms)
        self.n_pkt = np.zeros(B, np.int64)
        self.t_last_pkt = np.zeros(B, np.int64)
        self.t_now = np.zeros(B, np.int64)
        self.fring = np.zeros((B, self.FW), bool)
        self.ex = np.zeros(B, bool)
        self.ey = np.zeros(B, bool)
        self.gmax = np.zeros((B, 2), np.int32)
        self.cmd_xy = np.zeros((B, M, 2), np.int32)
        self.cmd_t = np.zeros((B, M), np.int64)
        self.n_cmd = np.zeros(B, np.int64)
        self.votes_blue = np.zeros(B, np.int64)
        self.votes_diff = np.zeros(B, np.int64)
        self.mode_blue = np.zeros(B, bool)  # False = |diff| (SPEC nominal) until the votes say otherwise
        self.diff = np.zeros((B, 2), np.int32)
        self.steps_since_junction = np.zeros(B, np.int64)
        self.junction_detected = np.zeros(B, bool)

    @staticmethod
    def _push(ring: np.ndarray, rows: np.ndarray, value) -> None:
        ring[rows, 1:] = ring[rows, :-1]
        ring[rows, 0] = value

    # ------------------------------------------------------------------------------------------ updates
    def clear_step_flags(self) -> None:
        """Start of an env step: ``junction_detected`` then reports detections on any packet of this step."""
        self.junction_detected[:] = False

    def set_now(self, t) -> None:
        """Client time of the observation (ages in ``build`` are relative to it).  ``on_packet`` sets it to
        the packet's arrival; a command clock sets it to the step instant after ingesting the packets."""
        self.t_now = np.asarray(t, np.int64).reshape(self.B).copy()

    def on_packet(self, t, gx, gy, f8, f9, ex, ey, mask=None) -> None:
        """Ingest one packet per env; ``mask`` (bool[B]) restricts it to the envs that received one.  Inputs
        are full-length arrays (values outside ``mask`` are ignored)."""
        e = np.arange(self.B) if mask is None else np.flatnonzero(np.asarray(mask, bool))
        if e.size == 0:
            return
        t = np.asarray(t, np.int64).reshape(-1)[e]
        g = np.stack([np.asarray(gx).reshape(-1)[e], np.asarray(gy).reshape(-1)[e]], axis=1).astype(np.int32)
        f = np.stack([np.asarray(f8).reshape(-1)[e], np.asarray(f9).reshape(-1)[e]], axis=1).astype(np.int32)
        ex = np.asarray(ex, bool).reshape(-1)[e]
        ey = np.asarray(ey, bool).reshape(-1)[e]
        self.steps_since_junction[e] += 1
        first = self.n_snap[e] == 0
        # a green change < min_isi after the last accepted snapshot cannot be a new snapshot (the app refreshes
        # every >= 30 ms, SPEC section 5): it is per-packet noise on the same snapshot and is ignored
        fresh = (t - self.snap_t[e, 0]) >= self.min_isi_us
        changed = first | ((g != self.snap_xy[e, 0]).any(axis=1) & fresh)
        cl = np.flatnonzero(changed)  # local (within e) indices
        if cl.size:
            c = e[cl]
            hadl = cl[~first[cl]]
            had = e[hadl]
            if had.size:
                delta = (g[hadl] - self.snap_xy[had, 0]).astype(np.float64)
                d = np.sqrt((delta * delta).sum(axis=1))
                dt = (t[hadl] - self.snap_t[had, 0]) / US_PER_MS
                jump = d > self.jump_factor * self.v_ref[had]
                prev = (self.snap_xy[had, 0] - self.snap_xy[had, 1]).astype(np.float64)
                dp = np.sqrt((prev * prev).sum(axis=1))
                cos = (delta * prev).sum(axis=1) / np.maximum(d * dp, 1e-9)
                rev = (self.n_snap[had] >= 2) & (cos < self.turn_cos)  # sharp turn (> 60 deg by default)
                j = had[jump | rev]
                self.steps_since_junction[j] = 0
                self.junction_detected[j] = True
                self._push(self.dring, had, d)
                self._push(self.iring, had, dt)
                self.v_ref[had] = np.maximum(np.nanmedian(self.dring[had], axis=1), 1.0)
                self.isi_ms[had] = np.nanmean(self.iring[had], axis=1)
            self._push(self.snap_xy, c, g[cl])
            self._push(self.snap_t, c, t[cl])
            fcl = cl[first[cl]]
            fc = e[fcl]
            if fc.size:  # pad the whole ring with the first snapshot
                self.snap_xy[fc] = g[fcl][:, None]
                self.snap_t[fc] = t[fcl][:, None]
                self.steps_since_junction[fc] = 0
                self.junction_detected[fc] = True
            self.n_snap[c] += 1
        hadpl = np.flatnonzero(self.n_pkt[e] > 0)
        hadp = e[hadpl]
        if hadp.size:
            self._push(self.pring, hadp, (t[hadpl] - self.t_last_pkt[hadp]) / US_PER_MS)
            self.pkt_ms[hadp] = np.nanmean(self.pring[hadp], axis=1)
        self.t_last_pkt[e] = t
        self.n_pkt[e] += 1
        self.t_now[e] = t
        self._push(self.fring, e, ex | ey)
        self.ex[e] = ex
        self.ey[e] = ey
        self.gmax[e] = np.maximum(self.gmax[e], g)
        # bytes 8-15 semantics: vote like TcpBackend._classify
        hc = self.n_cmd[e] > 0
        if hc.any():
            cmd = self.cmd_xy[e]
            eq_blue = (cmd == f[:, None]).all(axis=2).any(axis=1) & hc
            eq_diff = (np.abs(g[:, None] - cmd) == f[:, None]).all(axis=2).any(axis=1) & hc
            self.votes_blue[e] += eq_blue & ~eq_diff
            self.votes_diff[e] += eq_diff & ~eq_blue
            vb, vd, V = self.votes_blue[e], self.votes_diff[e], self.detect_votes
            self.mode_blue[e] = np.where((vb >= V) & (vb >= 3 * vd), True,
                                         np.where((vd >= V) & (vd >= 3 * vb), False, self.mode_blue[e]))
        self.diff[e] = np.where(self.mode_blue[e][:, None], np.abs(g - f), f).astype(np.int32)

    def abs_diff(self, gx, gy, f8, f9, mask=None) -> np.ndarray:
        """Bytes 8-15 of a packet converted to |green - blue| per the current per-env mode vote ((B, 2) int32;
        rows outside ``mask`` are 0).  Used to hand controllers ``abs_diff`` semantics regardless of the wire."""
        g = np.stack([np.asarray(gx).reshape(-1), np.asarray(gy).reshape(-1)], axis=1).astype(np.int32)
        f = np.stack([np.asarray(f8).reshape(-1), np.asarray(f9).reshape(-1)], axis=1).astype(np.int32)
        out = np.where(self.mode_blue[:, None], np.abs(g - f), f).astype(np.int32)
        if mask is not None:
            out[~np.asarray(mask, bool)] = 0
        return out

    def on_command(self, t_send, xy, mask=None) -> None:
        """A 'P' sent per env (``mask`` bool[B]: only those envs sent one — a guard-withheld step sends nothing)."""
        t_send = np.broadcast_to(np.asarray(t_send, np.int64), (self.B,))
        xy = np.asarray(xy, np.int32).reshape(self.B, 2)
        rows = np.arange(self.B) if mask is None else np.flatnonzero(np.asarray(mask, bool))
        if rows.size == 0:
            return
        self._push(self.cmd_xy, rows, xy[rows])
        self._push(self.cmd_t, rows, t_send[rows])
        first = rows[self.n_cmd[rows] == 0]
        if first.size:
            self.cmd_xy[first] = xy[first][:, None]
            self.cmd_t[first] = t_send[first][:, None]
        self.n_cmd[rows] += 1

    # ------------------------------------------------------------------------------------------ outputs
    @property
    def green(self) -> np.ndarray:
        return self.snap_xy[:, 0]

    def pane_estimate(self) -> np.ndarray:
        """(B, 2) float: running max of observed green + inset, floored at pane_floor."""
        est = self.gmax.astype(np.float64) + self.inset
        return np.maximum(est, np.asarray(self.pane_floor, np.float64))

    def state(self, t_send, sg, two_t, speed, size, backend=None) -> EnvState:
        has = self.n_cmd > 0
        prev = np.where(has[:, None], self.cmd_xy[:, 0], self.green)
        return EnvState(
            t_now=self.t_now, t_send=np.asarray(t_send, np.int64), green=self.green, v_ref=self.v_ref,
            isi_ms=self.isi_ms, pkt_ms=self.pkt_ms, sg=np.asarray(sg, np.int32), two_t=np.asarray(two_t, np.float64),
            speed=np.asarray(speed, np.int32), size=np.asarray(size, np.float64), prev_cmd=prev.astype(np.int32),
            has_cmd=has, diff=self.diff, ex=self.ex, ey=self.ey, steps_since_junction=self.steps_since_junction,
            backend=backend,
        )

    def build(self, st: EnvState) -> np.ndarray:
        B = self.B
        t_now = self.t_now
        g0 = self.snap_xy[:, 0]
        vr = self.v_ref[:, None, None]
        rel = (self.snap_xy - g0[:, None]).astype(np.float64) / vr
        age = (t_now[:, None] - self.snap_t) / US_PER_100MS
        snap_feat = np.concatenate([rel, age[..., None]], axis=2).reshape(B, 3 * self.K)
        timing = np.stack([
            (t_now - self.snap_t[:, 0]) / US_PER_100MS,
            self.isi_ms / 100.0,
            self.pkt_ms / 10.0,
        ], axis=1)
        has = (self.n_cmd > 0)[:, None, None]
        crel = np.where(has, (self.cmd_xy - g0[:, None]).astype(np.float64) / vr, 0.0)
        cage = np.where(has[:, :, 0], (t_now[:, None] - self.cmd_t) / US_PER_100MS, 0.0)
        cmd_feat = np.concatenate([crel, cage[..., None]], axis=2).reshape(B, 3 * self.M)
        flags = np.stack([self.ex, self.ey, self.fring.mean(axis=1)], axis=1).astype(np.float64)
        two_t = st.two_t.astype(np.float64)
        dd = self.diff.astype(np.float64) / two_t[:, None]
        sg = st.sg.astype(np.float64)
        tol = np.stack([two_t / 50.0, sg / 56.0, (sg - 20.0) / 56.0], axis=1)
        absg = g0.astype(np.float64) / self.pane_estimate()
        junc = (np.clip(self.steps_since_junction, 0, self.junction_clip) / self.junction_clip)[:, None]
        parts = [snap_feat, timing, cmd_feat, flags, dd, tol, absg, junc]
        if self.extra_features is not None:
            ex = np.asarray(self.extra_features(st), np.float64).reshape(B, -1)
            if ex.shape[1] != self.extra_dim:
                raise ValueError(f"extra_features returned {ex.shape[1]} features, expected {self.extra_dim}")
            parts.append(ex)
        out = np.concatenate(parts, axis=1)
        out = np.nan_to_num(out, nan=0.0, posinf=self.clip, neginf=-self.clip)
        return np.clip(out, -self.clip, self.clip).astype(np.float32)

    def feature_names(self) -> list[str]:
        names = [f"snap{j}_{c}" for j in range(self.K) for c in ("dx", "dy", "age")]
        names += ["t_since_snap", "isi", "pkt_interval"]
        names += [f"cmd{j}_{c}" for j in range(self.M) for c in ("dx", "dy", "age")]
        names += ["ex", "ey", "flag_frac", "diff_x", "diff_y", "two_t", "sg", "sg_off", "abs_gx", "abs_gy",
                  "since_junction"]
        names += [f"extra{j}" for j in range(self.extra_dim)]
        return names
