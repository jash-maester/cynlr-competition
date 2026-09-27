"""Observation for the online SAC actor, built only from packet fields and our own commands.

Everything positional is relative to the NEWEST green snapshot (bytes 0-7) and divided by S = scale_px (50).
Times are in units of 100 ms. Layout (defaults K = 6, M = 4, flag_history = 8, box_features on) -> obs_dim = 60:

    idx     n   feature
    0-17   18   last K distinct green snapshots, newest first: (dx, dy, age) each; dx = (g_i - g_newest) / S,
                age = (t_now - t_first_seen_i) / 100 ms. Missing (start-up) entries repeat the oldest one.
    18-19   2   green velocity from the last two distinct snapshots, px/ms * 10  (clip +-50)
    20      1   time since the newest snapshot changed / 100 ms
    21-22   2   flags (ex, ey) of the newest packet (1 = miss)
    23-38  16   flags (ex, ey) of the 8 packets before it, newest first (0 before any packet)
    39-40   2   bytes 8-15 of the newest packet / S   (|green_snapshot - blue| per axis)
    41-52  12   last M own commands, newest first: ((cx - gx_send) / S, (cy - gy_send) / S, age), where g_send is
                the newest green snapshot when the command was sent; missing -> (0, 0, age_clip)
    53      1   recent applied fraction (responsiveness monitor)
    54-55   2   size / 100, speed / 500
    56-59   4   (box_features) (x_hi - gx) / S, (gx - x_lo) / S, (y_hi - gy) / S, (gy - y_lo) / S for the
                effective command box (trust region within the probed reach): where commands get clipped

Positions are clipped to +-pos_clip, ages to age_clip; the result is float32 and always finite.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from chase.protocol import Observation


class StateBuilder:
    def __init__(self, size: float = 50.0, speed: float = 200.0, scale_px: float = 50.0, k_snapshots: int = 6,
                 m_commands: int = 4, flag_history: int = 8, box_features: bool = True, pos_clip: float = 30.0,
                 age_clip: float = 10.0, vel_clip: float = 50.0, adapt_features: bool = False) -> None:
        self.size, self.speed = float(size), float(speed)
        self.S = float(scale_px)
        self.K, self.M, self.H = int(k_snapshots), int(m_commands), int(flag_history)
        self.box_features = bool(box_features)
        self.pos_clip, self.age_clip, self.vel_clip = float(pos_clip), float(age_clip), float(vel_clip)
        self._snaps: deque[tuple[int, int, int]] = deque(maxlen=self.K)  # (t_first_seen_us, gx, gy)
        self._flags: deque[tuple[bool, bool]] = deque(maxlen=self.H + 1)
        self._cmds: deque[tuple[int, float, float]] = deque(maxlen=self.M)  # (t_us, cx - gx, cy - gy)
        self._last: Observation | None = None
        self.adapt_features = bool(adapt_features)  # + fast offset / S and per-axis hit rates (chase/online/adapt.py)
        self.obs_dim = (3 * self.K + 2 + 1 + 2 + 2 * self.H + 2 + 3 * self.M + 1 + 2 + (4 if self.box_features else 0)
                        + (4 if self.adapt_features else 0))

    # ---------------------------------------------------------------------------------- inputs
    @property
    def ready(self) -> bool:
        return self._last is not None

    @property
    def snapshot_id(self) -> int | None:
        """Arrival time (us) of the newest distinct green snapshot: changes exactly when a new snapshot arrives."""
        return self._snaps[-1][0] if self._snaps else None

    @property
    def green(self) -> tuple[int, int] | None:
        """Newest green snapshot (gx, gy)."""
        if not self._snaps:
            return None
        _, gx, gy = self._snaps[-1]
        return gx, gy

    def green_before(self, t_us: int) -> tuple[int, int]:
        """Newest snapshot first seen at or before t_us (the oldest kept one if all are newer)."""
        for t, gx, gy in reversed(self._snaps):
            if t <= t_us:
                return gx, gy
        _, gx, gy = self._snaps[0]
        return gx, gy

    @property
    def last_packet(self) -> Observation | None:
        return self._last

    def reset(self) -> None:
        self._snaps.clear()
        self._flags.clear()
        self._cmds.clear()
        self._last = None

    def on_packet(self, t_us: int, o: Observation) -> None:
        if not self._snaps or (o.gx, o.gy) != self._snaps[-1][1:]:
            self._snaps.append((int(t_us), int(o.gx), int(o.gy)))
        self._flags.append((bool(o.ex), bool(o.ey)))
        self._last = o

    def on_command(self, t_us: int, x: int, y: int) -> None:
        g = self.green
        if g is None:
            return
        self._cmds.append((int(t_us), float(x - g[0]), float(y - g[1])))

    # ---------------------------------------------------------------------------------- features
    def velocity_px_per_ms(self) -> tuple[float, float]:
        if len(self._snaps) < 2:
            return 0.0, 0.0
        t1, x1, y1 = self._snaps[-1]
        t0, x0, y0 = self._snaps[-2]
        dt_ms = (t1 - t0) / 1000.0
        if dt_ms <= 0:
            return 0.0, 0.0
        return (x1 - x0) / dt_ms, (y1 - y0) / dt_ms

    def build(self, t_us: int, applied_frac: float = 1.0,
              box: tuple[float, float, float, float] | None = None, adapt_ctx: np.ndarray | None = None) -> np.ndarray:
        """Observation at time t_us. `box` = (x_lo, x_hi, y_lo, y_hi) of the effective command box."""
        out = np.zeros(self.obs_dim, dtype=np.float32)
        if not self._snaps or self._last is None:
            return out
        S, pc, ac = self.S, self.pos_clip, self.age_clip
        _, gx, gy = self._snaps[-1]
        snaps = list(self._snaps)[::-1]  # newest first
        while len(snaps) < self.K:
            snaps.append(snaps[-1])
        i = 0
        for ts, x, y in snaps:
            out[i] = np.clip((x - gx) / S, -pc, pc)
            out[i + 1] = np.clip((y - gy) / S, -pc, pc)
            out[i + 2] = np.clip((t_us - ts) / 1e5, 0.0, ac)
            i += 3
        vx, vy = self.velocity_px_per_ms()
        out[i] = np.clip(vx * 10.0, -self.vel_clip, self.vel_clip)
        out[i + 1] = np.clip(vy * 10.0, -self.vel_clip, self.vel_clip)
        i += 2
        out[i] = np.clip((t_us - self._snaps[-1][0]) / 1e5, 0.0, ac)
        i += 1
        flags = list(self._flags)[::-1]  # newest first
        out[i], out[i + 1] = float(flags[0][0]), float(flags[0][1])
        i += 2
        for j in range(self.H):
            if j + 1 < len(flags):
                out[i + 2 * j], out[i + 2 * j + 1] = float(flags[j + 1][0]), float(flags[j + 1][1])
        i += 2 * self.H
        o = self._last
        out[i] = np.clip(abs(o.bx) / S, 0.0, pc)
        out[i + 1] = np.clip(abs(o.by) / S, 0.0, pc)
        i += 2
        cmds = list(self._cmds)[::-1]
        for j in range(self.M):
            if j < len(cmds):
                tc, ox, oy = cmds[j]
                out[i], out[i + 1] = np.clip(ox / S, -pc, pc), np.clip(oy / S, -pc, pc)
                out[i + 2] = np.clip((t_us - tc) / 1e5, 0.0, ac)
            else:
                out[i + 2] = ac
            i += 3
        out[i] = float(np.clip(applied_frac, 0.0, 1.0)) if np.isfinite(applied_frac) else 1.0
        i += 1
        out[i], out[i + 1] = self.size / 100.0, self.speed / 500.0
        i += 2
        if self.box_features:
            if box is not None:
                x_lo, x_hi, y_lo, y_hi = box
                out[i] = np.clip((x_hi - gx) / S, -pc, pc)
                out[i + 1] = np.clip((gx - x_lo) / S, -pc, pc)
                out[i + 2] = np.clip((y_hi - gy) / S, -pc, pc)
                out[i + 3] = np.clip((gy - y_lo) / S, -pc, pc)
            i += 4
        if self.adapt_features:
            if adapt_ctx is not None:
                out[i:i + 4] = np.clip(np.asarray(adapt_ctx, np.float32), -pc, pc)
            i += 4
        assert i == self.obs_dim
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
