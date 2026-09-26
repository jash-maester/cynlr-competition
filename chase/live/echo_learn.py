"""Echo + learned offset: the simplest closed-loop tracker, built only from the packet fields.

command = green_packet + v_hat * tau + (Sg - 20), clipped to the learned reachable range.

* green_packet: bytes 0-7 (a stale snapshot of the green).
* v_hat: green velocity from the last two distinct snapshots (px per ms).
* tau: the lead time, learned online by an epsilon-greedy bandit over a small grid. The reward of a tau is the
  share of packets whose live hit flags (bytes 16-17) report a hit while that tau was in use. Learning the offset
  this way needs no model of the app's timing: the bandit finds whatever lead compensates the staleness + delay.
* Sg - 20: the scoring rule's size offset (the app compares (P + ButtonSize)/2 of the two dots; blue is 20 px).

Also reports the share of our commands the app actually applied (|g - cmd| == bytes 8-15 on both axes), which
separates controller misses from the app not taking commands.
"""
from __future__ import annotations

import random
from collections import deque


class EchoLearn:
    def __init__(self, size_pct: float = 50.0, taus_ms=(0, 20, 40, 60, 80, 100, 130, 160, 200), eps: float = 0.15,
                 window: int = 40, seed: int = 0) -> None:
        self.off = int(round(0.56 * size_pct)) - 20
        self.taus = list(taus_ms)
        self.eps = float(eps)
        self.window = int(window)
        self.rng = random.Random(seed)
        self.hits = [0] * len(self.taus)
        self.n = [0] * len(self.taus)
        self.arm = 0
        self.left = self.window
        self.snaps: deque[tuple[float, int, int]] = deque(maxlen=3)
        self.cmds: deque[tuple[float, int, int]] = deque(maxlen=64)
        self.n_pk = 0
        self.n_applied = 0
        self.reach = None  # optional chase.live.reach.ReachLimiter

    def observe(self, t_ms: float, gx: int, gy: int, d8: int, d9: int, ex: bool, ey: bool) -> None:
        if not self.snaps or (gx, gy) != self.snaps[-1][1:]:
            self.snaps.append((t_ms, gx, gy))
        self.n_pk += 1
        if any(abs(gx - cx) == d8 and abs(gy - cy) == d9 for _, cx, cy in list(self.cmds)[-8:]):
            self.n_applied += 1
        self.n[self.arm] += 1
        self.hits[self.arm] += int(not ex and not ey)
        self.left -= 1
        if self.left <= 0:  # next arm: explore with prob eps, else the best mean hit rate so far
            if self.rng.random() < self.eps or min(self.n) == 0:
                untried = [i for i, k in enumerate(self.n) if k == 0]
                self.arm = self.rng.choice(untried or list(range(len(self.taus))))
            else:
                self.arm = max(range(len(self.taus)), key=lambda i: self.hits[i] / self.n[i])
            self.left = self.window

    def command(self, t_ms: float) -> tuple[int, int] | None:
        if not self.snaps:
            return None
        t1, x1, y1 = self.snaps[-1]
        vx = vy = 0.0
        if len(self.snaps) >= 2:
            t0, x0, y0 = self.snaps[-2]
            if t1 > t0:
                vx, vy = (x1 - x0) / (t1 - t0), (y1 - y0) / (t1 - t0)
        tau = self.taus[self.arm]
        x, y = int(round(x1 + vx * tau)) + self.off, int(round(y1 + vy * tau)) + self.off
        if self.reach is not None:
            x, y = self.reach.clip(x, y)
        x, y = max(28, x), max(28, y)
        self.cmds.append((t_ms, x, y))
        return x, y

    def summary(self) -> dict:
        rates = {self.taus[i]: round(self.hits[i] / self.n[i], 3) for i in range(len(self.taus)) if self.n[i]}
        best = max(rates, key=rates.get) if rates else None
        return {"packets": self.n_pk, "applied_pct": round(100 * self.n_applied / max(self.n_pk, 1), 1),
                "hit_rate_by_tau_ms": rates, "best_tau_ms": best}
