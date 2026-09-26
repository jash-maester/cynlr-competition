"""Learn the app's reachable command range from the packet stream (TCP only).

The app clamps every 'P' command into a box fixed when it starts, and that box need not cover the area the green
moves in (measured on the Windows test laptop: blue x capped at 673 while the green reached x = 1088). Every command
outside the box also makes the app log an "Out of Screen Bound" message inside its command loop, so a stream of
them backs the loop up and delays all later commands by seconds.

`ReachLimiter` learns the box from data the client already has. Bytes 8–15 are |green − blue| per axis, so for each
packet the blue is one of g − d or g + d. While the latest command c has been applied, |g − c| == d. When it has not
and c lies beyond some value v on an axis, a blue stuck at v across many packets, while the commanded values vary
past it, is the clamp. After `votes` consistent packets the limit is locked, and every later command is clipped to
it: a handful of out-of-range commands once, then none.
"""
from __future__ import annotations

from collections import Counter, deque


class ReachLimiter:
    def __init__(self, lo: tuple[int, int] = (28, 28), votes: int = 8, lag_ms: float = 12.0,
                 window_ms: float = 60.0) -> None:
        self.lo = [int(lo[0]), int(lo[1])]
        self.hi: list[int | None] = [None, None]
        self.lo_learned = [False, False]
        self.votes = int(votes)
        self.lag_ms = float(lag_ms)
        self.window_ms = float(window_ms)
        self._cmds: deque[tuple[float, int, int]] = deque(maxlen=256)
        self._hi_votes = [Counter(), Counter()]
        self._lo_votes = [Counter(), Counter()]
        self.n_clipped = 0

    # -- commands -------------------------------------------------------------------------------------------
    def clip(self, x: int, y: int) -> tuple[int, int]:
        out = []
        for a, v in enumerate((int(x), int(y))):
            w = max(v, self.lo[a])
            if self.hi[a] is not None:
                w = min(w, self.hi[a])
            out.append(w)
        if (out[0], out[1]) != (int(x), int(y)):
            self.n_clipped += 1
        return out[0], out[1]

    def record(self, t_ms: float, x: int, y: int) -> None:
        self._cmds.append((float(t_ms), int(x), int(y)))

    # -- packets --------------------------------------------------------------------------------------------
    def observe(self, t_ms: float, gx: int, gy: int, d8: int, d9: int) -> None:
        """One packet in |diff| mode. Votes for a clamp value on each axis where the recent commands overshoot."""
        recent = [c for c in self._cmds if self.lag_ms <= t_ms - c[0] <= self.window_ms]
        if len(recent) < 3:
            return
        for a, (g, d) in enumerate(((gx, d8), (gy, d9))):
            if self.hi[a] is not None and self.lo_learned[a]:
                continue
            cs = [c[1 + a] for c in recent]
            if any(abs(int(g) - c) == int(d) for c in cs):
                continue  # a recent command explains this axis: nothing is clamped here
            cands = {int(g) - int(d), int(g) + int(d)}
            lo_c, hi_c = min(cs), max(cs)
            for v in cands:
                if v < lo_c and self.hi[a] is None:       # blue below every recent command: a high clamp
                    self._hi_votes[a][v] += 1
                    if self._dominant(self._hi_votes[a]) is not None:
                        self.hi[a] = self._dominant(self._hi_votes[a])
                elif v > hi_c and not self.lo_learned[a]:  # blue above every recent command: a low clamp
                    self._lo_votes[a][v] += 1
                    if self._dominant(self._lo_votes[a]) is not None:
                        self.lo[a], self.lo_learned[a] = self._dominant(self._lo_votes[a]), True

    def _dominant(self, votes: Counter) -> int | None:
        """The clamp value: it stays fixed while the green moves, so it must clearly out-vote everything else
        (the mirror candidate g + d moves with the green and only collects scattered votes)."""
        top = votes.most_common(2)
        if not top or top[0][1] < self.votes:
            return None
        if len(top) > 1 and top[0][1] < 3 * top[1][1]:
            return None
        return int(top[0][0])

    def diagnostics(self) -> dict:
        return {"reach_hi_x": -1 if self.hi[0] is None else self.hi[0],
                "reach_hi_y": -1 if self.hi[1] is None else self.hi[1],
                "reach_lo_x": self.lo[0], "reach_lo_y": self.lo[1], "reach_clipped": self.n_clipped}
