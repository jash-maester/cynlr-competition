"""Was a command applied, and applied in time? (online SAC)

A packet shows command c applied on axis a when |g_a - c_a| == b_a (bytes 0-7 are the green snapshot g, bytes 8-15
are |g - blue| per axis). `CommandTracker` checks every packet against the commands sent in the last `window_ms`
and decides each command `window_ms` after it was sent:

* applied        both axes matched in the same packet within the window (the loose test: the monitor uses it);
* verified       applied, and the (x, y) pair is FRESH: no identical command was sent between `fresh_ms` and
                 `window_ms` before it. Without freshness a lagging app that shows an older identical command would
                 look like it applied this one; with it, a match within the window proves timely application for any
                 lag between `window_ms` and `fresh_ms`. Transitions are tagged with this.
* axis_verified  the same per axis (axis value fresh + matched on that axis within the window);
* axis_failed    no packet within the window matched on that axis.
Matched-but-not-fresh is ambiguous on that axis (neither verified nor failed).
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field


@dataclass(slots=True)
class Cmd:
    id: int
    t_us: int
    x: int
    y: int
    fresh: tuple[bool, bool]
    fresh_xy: bool
    tag: dict = field(default_factory=dict)
    hit: list = field(default_factory=lambda: [False, False])
    hit_xy: bool = False
    t_match_us: int = -1


@dataclass(slots=True)
class Outcome:
    id: int
    t_us: int
    x: int
    y: int
    applied: bool
    verified: bool
    axis_verified: tuple[bool, bool]
    axis_failed: tuple[bool, bool]
    delay_us: int  # first full match - send time (-1 if never)
    tag: dict


class CommandTracker:
    def __init__(self, window_ms: float = 150.0, fresh_ms: float = 2000.0) -> None:
        self.window_us = int(window_ms * 1000)
        self.fresh_us = int(fresh_ms * 1000)
        self._young: deque[tuple[int, int, int]] = deque()  # sent < window ago
        self._old: deque[tuple[int, int, int]] = deque()    # sent window .. fresh ago (counted)
        self._cx: Counter = Counter()
        self._cy: Counter = Counter()
        self._cxy: Counter = Counter()
        self._pending: deque[Cmd] = deque()
        self._next_id = 0

    def _age_history(self, t_us: int) -> None:
        while self._young and t_us - self._young[0][0] >= self.window_us:
            item = self._young.popleft()
            self._old.append(item)
            _, x, y = item
            self._cx[x] += 1
            self._cy[y] += 1
            self._cxy[(x, y)] += 1
        while self._old and t_us - self._old[0][0] >= self.fresh_us:
            _, x, y = self._old.popleft()
            for c, k in ((self._cx, x), (self._cy, y), (self._cxy, (x, y))):
                c[k] -= 1
                if c[k] <= 0:
                    del c[k]

    def register(self, t_us: int, x: int, y: int, **tag) -> Cmd:
        """Record a command just sent (the coordinates actually on the wire)."""
        t_us, x, y = int(t_us), int(x), int(y)
        self._age_history(t_us)
        c = Cmd(self._next_id, t_us, x, y, (x not in self._cx, y not in self._cy), (x, y) not in self._cxy, tag)
        self._next_id += 1
        self._young.append((t_us, x, y))
        self._pending.append(c)
        return c

    def on_packet(self, t_us: int, gx: int, gy: int, b8: int, b9: int) -> None:
        for c in self._pending:
            if t_us - c.t_us > self.window_us:
                continue
            mx = abs(gx - c.x) == b8
            my = abs(gy - c.y) == b9
            if mx:
                c.hit[0] = True
            if my:
                c.hit[1] = True
            if mx and my and not c.hit_xy:
                c.hit_xy = True
                c.t_match_us = int(t_us)

    def expire(self, t_us: int) -> list[Outcome]:
        """Decide every command sent more than `window_ms` ago."""
        out: list[Outcome] = []
        while self._pending and t_us - self._pending[0].t_us > self.window_us:
            c = self._pending.popleft()
            av = (c.hit[0] and c.fresh[0], c.hit[1] and c.fresh[1])
            out.append(Outcome(c.id, c.t_us, c.x, c.y, c.hit_xy, c.hit_xy and c.fresh_xy, av,
                               (not c.hit[0], not c.hit[1]),
                               (c.t_match_us - c.t_us) if c.hit_xy else -1, c.tag))
        return out

    def flush(self) -> list[Outcome]:
        """Decide everything pending now (e.g. at shutdown)."""
        return self.expire(1 << 62)

    @property
    def n_pending(self) -> int:
        return len(self._pending)


class ResponsivenessMonitor:
    """Applied share of our commands over the last `window_s`. Below `low_frac` (with >= `min_n` decided commands)
    the app is declared unresponsive; `recovered()` is decided by the caller's hold logic (see actor)."""

    def __init__(self, window_s: float = 2.0, low_frac: float = 0.2, min_n: int = 50) -> None:
        self.window_s = float(window_s)
        self.low_frac = float(low_frac)
        self.min_n = int(min_n)
        self._q: deque[tuple[float, bool]] = deque()
        self._n_ok = 0

    def observe(self, t_s: float, applied: bool) -> None:
        self._q.append((float(t_s), bool(applied)))
        self._n_ok += int(applied)
        self._trim(t_s)

    def _trim(self, t_s: float) -> None:
        while self._q and t_s - self._q[0][0] > self.window_s:
            _, ok = self._q.popleft()
            self._n_ok -= int(ok)

    def frac(self, t_s: float | None = None) -> float:
        if t_s is not None:
            self._trim(t_s)
        return self._n_ok / len(self._q) if self._q else 1.0

    def n(self) -> int:
        return len(self._q)

    def unresponsive(self, t_s: float) -> bool:
        self._trim(t_s)
        return len(self._q) >= self.min_n and self._n_ok / len(self._q) < self.low_frac

    def clear(self) -> None:
        self._q.clear()
        self._n_ok = 0


class PacketShare:
    """Share of packets over the last `window_s` for which a predicate held (e.g. 'shows the held command')."""

    def __init__(self, window_s: float = 1.0) -> None:
        self.window_s = float(window_s)
        self._q: deque[tuple[float, bool]] = deque()
        self._n_ok = 0

    def add(self, t_s: float, ok: bool) -> None:
        self._q.append((float(t_s), bool(ok)))
        self._n_ok += int(ok)
        while self._q and t_s - self._q[0][0] > self.window_s:
            _, o = self._q.popleft()
            self._n_ok -= int(o)

    def share(self) -> float:
        return self._n_ok / len(self._q) if self._q else 0.0

    def n(self) -> int:
        return len(self._q)

    def clear(self) -> None:
        self._q.clear()
        self._n_ok = 0
