"""Where may the blue be commanded? ReachProbe (measure the app's clamp) + TrustRegion (clip every command).

The app clamps every 'P' command into a box fixed at app start (it differs between launches: x_hi seen at 203, 444,
595, 673), and each out-of-range command makes it log a message inside its command loop: ~1 s of them backs the
loop up for seconds. So no command may ever leave the reachable box, and the box has to be MEASURED, not learned by
trial and error on the live stream (chase/live/reach.py misfired on lagging data).

ReachProbe (run at session start, after every reconnect and after 30 s of an unrecovered hold):
  per axis (x, then y):
    1. hold the safe point S = (300, 300) for 300 ms;
    2. send the far command on that axis (e.g. (4000, 300)) every tick for 250 ms (<= 32 far commands per axis);
    3. from the far phase until `tail_ms` after it, for every packet whose OTHER axis already shows S
       (|g_o - S_o| == b_o) and whose probed axis has left S (neither candidate == S_a), vote for both candidates
       g_a - b_a and g_a + b_a. The clamp stays put while the green moves; its mirror 2g - clamp moves with every
       snapshot, so the clamp is the mode. Accept it with >= 5 votes from >= 2 distinct green values and a top count
       >= 3x the second;
    4. hold S for 1.5 s and require that >= 80 % of the packets in the last 1 s show S before the next axis
       (a few far commands disturb the app for ~1 s).
  reach_hi = clamp - 2. A failed axis falls back to 560 (verified applied on every launch seen) and is re-probed
  60 s later. The low side is not probed: lo stays at 28 (everything above 28 has been applied).

TrustRegion: the box [lo, hi] every command is clipped to, with hi <= reach_hi (probed) and <= hard_cap.
  GROW: an edge command (within edge_px of hi) verified applied (both axes, fresh) while the other commands are
        being applied raises that edge by grow_px (<= 1 per 0.5 s per axis, never above the reach / hard cap);
  SHRINK: >= 20 consecutive edge commands on an axis NOT applied on that axis within the window, while the other
        commands ARE being applied (other-axis verified share >= 50 % over the last 1 s), lower that edge by 16 px and
        freeze its growth for 60 s (x freeze_backoff per repeat). Verification needs FRESH commands
        (chase/online/verify.py), so a lagging app (every command late) can neither grow nor shrink the box.
Every change is recorded in `events` (the actor writes them to events.jsonl).
"""
from __future__ import annotations

import math
from collections import Counter, deque

from chase.online.verify import Outcome

AXES = ("x", "y")


class TrustRegion:
    def __init__(self, lo=(28, 28), hi_init=(560, 640), hard_cap=(1900, 1200), edge_px: int = 8, grow_px: int = 8,
                 grow_min_interval_s: float = 0.5, shrink_px: int = 16, shrink_after: int = 20,
                 freeze_s: float = 60.0, freeze_backoff: float = 1.0, freeze_max_s: float = 1800.0,
                 other_window_s: float = 1.0, other_min_frac: float = 0.5, other_min_n: int = 10,
                 start_at_reach: bool = True) -> None:
        self.lo = [int(lo[0]), int(lo[1])]
        self.hard_cap = [int(hard_cap[0]), int(hard_cap[1])]
        self.hi = [min(int(hi_init[0]), self.hard_cap[0]), min(int(hi_init[1]), self.hard_cap[1])]
        self.reach = list(self.hard_cap)  # probed (or fallback) reach_hi; hard cap until known
        self.reach_probed = [False, False]
        self.edge_px, self.grow_px, self.shrink_px = int(edge_px), int(grow_px), int(shrink_px)
        self.grow_min_interval_s = float(grow_min_interval_s)
        self.shrink_after = int(shrink_after)
        self.freeze_s, self.freeze_backoff, self.freeze_max_s = float(freeze_s), float(freeze_backoff), float(freeze_max_s)
        self.other_window_s, self.other_min_frac = float(other_window_s), float(other_min_frac)
        self.other_min_n = int(other_min_n)
        self.start_at_reach = bool(start_at_reach)
        self.frozen_until = [-math.inf, -math.inf]
        self.last_grow = [-math.inf, -math.inf]
        self.n_shrinks = [0, 0]
        self.consec_fail = [0, 0]
        self._other: list[deque[tuple[float, bool]]] = [deque(), deque()]
        self._other_ok = [0, 0]
        self.n_clipped = 0
        self.n_cmds = 0
        self.events: list[dict] = []

    @classmethod
    def from_config(cls, c: dict) -> TrustRegion:
        keys = ("lo", "hi_init", "hard_cap", "edge_px", "grow_px", "grow_min_interval_s", "shrink_px", "shrink_after",
                "freeze_s", "freeze_backoff", "freeze_max_s", "other_window_s", "other_min_frac", "other_min_n",
                "start_at_reach")
        return cls(**{k: c[k] for k in keys if k in c})

    # ------------------------------------------------------------------------------------------ box
    def eff_hi(self, a: int) -> int:
        return min(self.hi[a], self.reach[a], self.hard_cap[a])

    def box(self) -> tuple[int, int, int, int]:
        """(x_lo, x_hi, y_lo, y_hi) every command is clipped to."""
        return self.lo[0], self.eff_hi(0), self.lo[1], self.eff_hi(1)

    def contains(self, x: float, y: float) -> tuple[bool, bool]:
        x_lo, x_hi, y_lo, y_hi = self.box()
        return (x_lo <= x <= x_hi), (y_lo <= y <= y_hi)

    def clip(self, x: float, y: float) -> tuple[int, int, tuple[bool, bool], bool]:
        """-> (x, y, edge flags, clipped). The result is always inside box()."""
        x_lo, x_hi, y_lo, y_hi = self.box()
        xi, yi = round(x), round(y)
        cx = min(max(xi, x_lo), x_hi)
        cy = min(max(yi, y_lo), y_hi)
        clipped = (cx, cy) != (xi, yi)
        self.n_cmds += 1
        self.n_clipped += int(clipped)
        return cx, cy, (cx >= x_hi - self.edge_px, cy >= y_hi - self.edge_px), clipped

    def set_reach(self, a: int, hi: int, probed: bool, t_s: float = 0.0) -> None:
        old = self.eff_hi(a)
        self.reach[a] = max(self.lo[a] + self.edge_px, min(int(hi), self.hard_cap[a]))
        self.reach_probed[a] = bool(probed)
        if probed and self.start_at_reach:
            self.hi[a] = self.reach[a]
        self.consec_fail[a] = 0
        self._log(t_s, a, "reach_probed" if probed else "reach_fallback", old, self.eff_hi(a), reach=self.reach[a])

    # ------------------------------------------------------------------------------------------ learning
    def _others_ok(self, a: int, t_s: float) -> bool:
        q = self._other[a]
        while q and t_s - q[0][0] > self.other_window_s:
            _, ok = q.popleft()
            self._other_ok[a] -= int(ok)
        return len(q) >= self.other_min_n and self._other_ok[a] >= self.other_min_frac * len(q)

    def observe(self, oc: Outcome, t_s: float) -> None:
        """Feed one decided command (CommandTracker.expire)."""
        for a in (0, 1):
            c = oc.x if a == 0 else oc.y
            hi = self.eff_hi(a)
            in_edge = hi - self.edge_px <= c <= hi + 2  # +2: TcpBackend may dither a coordinate by up to 2 px
            ev = bool(oc.axis_verified[1 - a] or (not in_edge and oc.axis_verified[a]))
            self._other[a].append((t_s, ev))
            self._other_ok[a] += int(ev)
            if not in_edge:
                continue
            if oc.axis_verified[a]:
                self.consec_fail[a] = 0
                # grow only on a FULL fresh match while the app demonstrably applies our commands: a single match
                # can be a coincidence (|g - c| == b also holds for the mirror c = 2g - blue), a few % under lag
                if oc.verified and self._others_ok(a, t_s):
                    self._maybe_grow(a, t_s)
            elif oc.axis_failed[a]:
                if self._others_ok(a, t_s):
                    self.consec_fail[a] += 1
                    if self.consec_fail[a] >= self.shrink_after:
                        self._shrink(a, t_s)
                else:
                    self.consec_fail[a] = 0

    def _maybe_grow(self, a: int, t_s: float) -> None:
        cap = min(self.reach[a], self.hard_cap[a])
        if self.hi[a] >= cap or t_s < self.frozen_until[a] or t_s - self.last_grow[a] < self.grow_min_interval_s:
            return
        old = self.eff_hi(a)
        self.hi[a] = min(self.hi[a] + self.grow_px, cap)
        self.last_grow[a] = t_s
        self._log(t_s, a, "grow", old, self.eff_hi(a))

    def _shrink(self, a: int, t_s: float) -> None:
        old = self.eff_hi(a)
        self.hi[a] = max(self.lo[a] + self.edge_px, old - self.shrink_px)
        freeze = min(self.freeze_s * (self.freeze_backoff ** self.n_shrinks[a]), self.freeze_max_s)
        self.frozen_until[a] = t_s + freeze
        self.n_shrinks[a] += 1
        self.consec_fail[a] = 0
        self._log(t_s, a, "shrink", old, self.eff_hi(a), freeze_s=freeze)

    def _log(self, t_s: float, a: int, kind: str, old: int, new: int, **kw) -> None:
        self.events.append({"t_s": round(float(t_s), 3), "axis": AXES[a], "change": kind, "from": int(old),
                            "to": int(new), **kw})

    def drain_events(self) -> list[dict]:
        ev, self.events = self.events, []
        return ev

    def diagnostics(self) -> dict:
        x_lo, x_hi, y_lo, y_hi = self.box()
        return {"x_hi": x_hi, "y_hi": y_hi, "x_lo": x_lo, "y_lo": y_lo, "reach_x": self.reach[0],
                "reach_y": self.reach[1], "reach_probed_x": self.reach_probed[0],
                "reach_probed_y": self.reach_probed[1], "shrinks_x": self.n_shrinks[0], "shrinks_y": self.n_shrinks[1],
                "clipped_pct": 100.0 * self.n_clipped / max(self.n_cmds, 1)}


class ReachProbe:
    """Measure the app's command clamp (hi) per axis; a tick-driven state machine (see the module docstring).

    Drive it with `command(t_ms)` once per control tick (returns (x, y, is_far)) and `on_packet(...)` for every packet;
    when `done`, `result` holds per axis: hi (clamp - margin, or None), status, votes.
    """

    def __init__(self, safe=(300, 300), far: int = 4000, axes=(0, 1), pre_hold_ms: float = 300.0,
                 far_ms: float = 250.0, tail_ms: float = 150.0, post_hold_ms: float = 1500.0,
                 check_ms: float = 1000.0, min_applied: float = 0.8, max_post_ms: float = 6000.0, min_votes: int = 5,
                 ratio: float = 3.0, margin: int = 2, max_far_per_axis: int = 32) -> None:
        self.safe = (int(safe[0]), int(safe[1]))
        self.far = int(far)
        self.axes = tuple(int(a) for a in axes)
        self.pre_hold_ms, self.far_ms, self.tail_ms = float(pre_hold_ms), float(far_ms), float(tail_ms)
        self.post_hold_ms, self.check_ms = float(post_hold_ms), float(check_ms)
        self.min_applied, self.max_post_ms = float(min_applied), float(max_post_ms)
        self.min_votes, self.ratio, self.margin = int(min_votes), float(ratio), int(margin)
        self.max_far_per_axis = int(max_far_per_axis)
        self.result: dict = {"hi": [None, None], "clamp": [None, None], "status": [None, None],
                             "votes": [None, None], "n_far": 0}
        self._i = -1
        self._phase = "idle"
        self._t_phase = 0.0
        self._far_end = 0.0
        self._n_far_axis = 0
        self._votes: Counter = Counter()
        self._post: deque[tuple[float, bool]] = deque()
        self.done = False

    @classmethod
    def from_config(cls, c: dict, axes=(0, 1)) -> ReachProbe:
        keys = ("safe", "far", "pre_hold_ms", "far_ms", "tail_ms", "post_hold_ms", "check_ms", "min_applied",
                "max_post_ms", "min_votes", "ratio", "margin", "max_far_per_axis")
        return cls(axes=axes, **{k: c[k] for k in keys if k in c})

    @property
    def axis(self) -> int | None:
        return self.axes[self._i] if 0 <= self._i < len(self.axes) else None

    @property
    def phase(self) -> str:
        return self._phase

    def start(self, t_ms: float) -> None:
        self._i = 0
        self._enter("pre", t_ms)
        if not self.axes:
            self.done = True

    def _enter(self, phase: str, t_ms: float) -> None:
        self._phase = phase
        self._t_phase = float(t_ms)
        if phase == "pre":
            self._votes = Counter()
            self._gs: dict[int, set[int]] = {}
            self._n_far_axis = 0
        elif phase == "post":
            self._far_end = float(t_ms)
            self._post.clear()

    def _decide_axis(self) -> None:
        """The clamp stays put while the green moves: rank candidates by votes, require >= min_votes, support from
        >= 2 distinct green values (a static green cannot separate the clamp from its mirror 2g - clamp) and a top
        count >= ratio x the runner-up."""
        a = self.axis
        assert a is not None
        top = self._votes.most_common(2)
        self.result["votes"][a] = [(int(v), int(n), len(self._gs.get(v, ()))) for v, n in top]
        if (top and top[0][1] >= self.min_votes and len(self._gs.get(top[0][0], ())) >= 2
                and (len(top) == 1 or top[0][1] >= self.ratio * top[1][1])):
            clamp = int(top[0][0])
            self.result["clamp"][a] = clamp
            self.result["hi"][a] = clamp - self.margin
            self.result["status"][a] = "ok"
        else:
            self.result["status"][a] = "ambiguous"

    def _next_axis(self, t_ms: float) -> None:
        self._i += 1
        if self._i >= len(self.axes):
            self._phase = "done"
            self.done = True
        else:
            self._enter("pre", t_ms)

    def command(self, t_ms: float) -> tuple[int, int, bool]:
        """The command to send at this tick: (x, y, is_far)."""
        if self.done or self._phase == "idle":
            return self.safe[0], self.safe[1], False
        el = t_ms - self._t_phase
        if self._phase == "pre" and el >= self.pre_hold_ms:
            self._enter("far", t_ms)
            el = 0.0
        if self._phase == "far" and (el >= self.far_ms or self._n_far_axis >= self.max_far_per_axis):
            self._enter("post", t_ms)
            el = 0.0
        if self._phase == "far":
            a = self.axis
            self._n_far_axis += 1
            self.result["n_far"] += 1
            return (self.far, self.safe[1], True) if a == 0 else (self.safe[0], self.far, True)
        if self._phase == "post":
            if self.result["status"][self.axis] is None and el >= self.tail_ms:
                self._decide_axis()
            if el >= self.post_hold_ms:
                share, n = self._post_share(t_ms)
                if n >= 5 and share >= self.min_applied:
                    self._next_axis(t_ms)
                elif el >= self.max_post_ms:
                    for a in self.axes[self._i:]:
                        if self.result["status"][a] is None:
                            self.result["status"][a] = "unresponsive"
                    self.result["status"][self.axis] = self.result["status"][self.axis] or "unresponsive"
                    self.result["unresponsive"] = True
                    self._phase = "done"
                    self.done = True
        return self.safe[0], self.safe[1], False

    def _post_share(self, t_ms: float) -> tuple[float, int]:
        while self._post and t_ms - self._post[0][0] > self.check_ms:
            self._post.popleft()
        n = len(self._post)
        return (sum(ok for _, ok in self._post) / n if n else 0.0), n

    def on_packet(self, t_ms: float, gx: int, gy: int, b8: int, b9: int) -> None:
        if self.done or self._phase in ("idle", "pre"):
            return
        a = self.axis
        g = (int(gx), int(gy))
        b = (int(b8), int(b9))
        s = self.safe
        if self._phase == "far" or (self._phase == "post" and t_ms - self._far_end <= self.tail_ms):
            o = 1 - a
            cands = {g[a] - b[a], g[a] + b[a]}
            # other axis at S (the app is applying our commands); probed axis NOT at S (blue has left the safe point)
            if abs(g[o] - s[o]) == b[o] and s[a] not in cands:
                for v in cands:
                    self._votes[v] += 1
                    self._gs.setdefault(v, set()).add(g[a])
        if self._phase == "post":
            self._post.append((float(t_ms), abs(g[0] - s[0]) == b[0] and abs(g[1] - s[1]) == b[1]))
