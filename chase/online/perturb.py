"""Scheduled perturbations for adaptation benchmarks on the live app (plans/11).

Every perturbation acts on the command after the policy and before the box clip, so the agent never observes it
directly: it has to infer it from what the packets show (hit flags, bytes 8-15). A config change is sent to the app
as a 'C' frame and deliberately NOT applied to the agent's own settings (size offset, features, reward 2T): that is
what a person moving the sliders does.

Schedule entries (seconds on the actor's schedule clock), from the `perturb:` config section:

    {kind: kick,   at_s, dur_s, px}               # offset of px in a random direction for dur_s (forces a miss)
    {kind: kicks,  from_s, to_s, every_s, px: [lo, hi], dur_s}        # a train of kicks (expanded at init)
    {kind: bias,   at_s, dur_s, dx, dy}           # constant offset for the block
    {kind: jitter, at_s, dur_s, sigma}            # Gaussian noise on every decision
    {kind: delay,  at_s, dur_s, ms}               # act on a green snapshot `ms` older
    {kind: config, at_s, speed, size, inform}     # one 'C' frame; blind to the agent unless inform: true
    {kind: mode,   at_s, dur_s, mode}             # force the actor mode (echo / eval control windows)
    {kind: lead,   at_s, dur_s, method, tau_ms, continuous}  # override the lead for the block (A/B experiments)
    {kind: random_curriculum, from_s, to_s, ...}  # early injection: random kicks, bias blocks and jitter bursts

Each block's start and end go to events.jsonl (`perturb_start` / `perturb_end`) for exact alignment in the report.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

KINDS = ("kick", "bias", "jitter", "delay", "config", "mode", "lead")


@dataclass
class Block:
    kind: str
    start: float
    end: float
    params: dict = field(default_factory=dict)
    id: int = 0


@dataclass
class Active:
    dx: float = 0.0
    dy: float = 0.0
    sigma: float = 0.0
    delay_ms: float = 0.0
    mode: str | None = None
    lead: dict | None = None  # lead override for the block: {method, tau_ms, continuous} (experiments)
    kinds: tuple[str, ...] = ()


def expand(schedule: list[dict], seed: int = 0) -> list[Block]:
    rng = random.Random(seed)
    out: list[Block] = []
    for e in schedule or []:
        k = e["kind"]
        if k == "kicks":
            t = float(e["from_s"])
            lo, hi = e.get("px", [60, 90])
            while t < float(e["to_s"]):
                ang = rng.uniform(0, 2 * math.pi)
                px = rng.uniform(float(lo), float(hi))
                out.append(Block("kick", t, t + float(e.get("dur_s", 0.25)),
                                 {"dx": round(px * math.cos(ang), 1), "dy": round(px * math.sin(ang), 1)}))
                t += float(e["every_s"])
        elif k == "random_curriculum":
            t0, t1 = float(e["from_s"]), float(e["to_s"])
            t = t0
            while t < t1:  # random kicks
                ang = rng.uniform(0, 2 * math.pi)
                px = rng.uniform(*e.get("kick_px", [40, 90]))
                out.append(Block("kick", t, t + float(e.get("kick_dur_s", 0.25)),
                                 {"dx": round(px * math.cos(ang), 1), "dy": round(px * math.sin(ang), 1)}))
                t += rng.uniform(*e.get("kick_every_s", [5, 10]))
            t, sign = t0 + float(e.get("bias_offset_s", 30)), 1.0
            while t < t1:  # alternating bias blocks on a random axis
                b = float(e.get("bias_px", 20)) * sign
                ax = rng.randint(0, 1)
                out.append(Block("bias", t, min(t + float(e.get("bias_dur_s", 60)), t1),
                                 {"dx": b if ax == 0 else 0.0, "dy": b if ax == 1 else 0.0}))
                t += float(e.get("bias_dur_s", 60)) + float(e.get("bias_gap_s", 30))
                sign = -sign
            t = t0 + float(e.get("jitter_offset_s", 60))
            while t < t1:  # jitter bursts
                out.append(Block("jitter", t, min(t + float(e.get("jitter_dur_s", 20)), t1),
                                 {"sigma": float(e.get("jitter_sigma", 10))}))
                t += float(e.get("jitter_every_s", 90))
        elif k in ("kick", "bias", "jitter", "delay", "mode", "lead"):
            p = {kk: v for kk, v in e.items() if kk not in ("kind", "at_s", "dur_s")}
            if k == "kick" and "px" in p:
                ang = rng.uniform(0, 2 * math.pi)
                px = float(p.pop("px"))
                p.update(dx=round(px * math.cos(ang), 1), dy=round(px * math.sin(ang), 1))
            out.append(Block(k, float(e["at_s"]), float(e["at_s"]) + float(e["dur_s"]), p))
        elif k == "config":
            out.append(Block("config", float(e["at_s"]), float(e["at_s"]),
                             {"speed": int(e["speed"]), "size": float(e["size"]),
                              "inform": bool(e.get("inform", False))}))
        else:
            raise ValueError(f"unknown perturbation kind {k!r}")
    out.sort(key=lambda b: (b.start, b.kind))
    for i, b in enumerate(out):
        b.id = i
    return out


class Perturber:
    def __init__(self, schedule: list[dict] | None, seed: int = 0) -> None:
        self.blocks = expand(schedule or [], seed)
        self.rng = random.Random(seed + 1)
        self._started: set[int] = set()
        self._ended: set[int] = set()

    @property
    def enabled(self) -> bool:
        return bool(self.blocks)

    def step(self, t_s: float) -> tuple[Active, list[dict], list[tuple[int, float, bool]]]:
        """State at schedule time t_s: the combined active perturbation, events to log, and config frames to send
        now as (speed, size, inform)."""
        act = Active()
        events: list[dict] = []
        configs: list[tuple[int, float, bool]] = []
        kinds = []
        for b in self.blocks:
            if b.start > t_s:
                break
            if b.kind == "config":
                if b.id not in self._started:
                    self._started.add(b.id)
                    self._ended.add(b.id)
                    configs.append((b.params["speed"], b.params["size"], b.params.get("inform", False)))
                    events.append({"kind": "perturb_start", "pid": b.id, "type": "config", "t_s": round(t_s, 3),
                                   **b.params})
                continue
            if t_s < b.end:
                if b.id not in self._started:
                    self._started.add(b.id)
                    events.append({"kind": "perturb_start", "pid": b.id, "type": b.kind, "t_s": round(t_s, 3),
                                   "dur_s": round(b.end - b.start, 3), **b.params})
                kinds.append(b.kind)
                if b.kind in ("kick", "bias"):
                    act.dx += float(b.params.get("dx", 0.0))
                    act.dy += float(b.params.get("dy", 0.0))
                elif b.kind == "jitter":
                    act.sigma = max(act.sigma, float(b.params["sigma"]))
                elif b.kind == "delay":
                    act.delay_ms = max(act.delay_ms, float(b.params["ms"]))
                elif b.kind == "mode":
                    act.mode = str(b.params["mode"])
                elif b.kind == "lead":
                    act.lead = dict(b.params)
            elif b.id in self._started and b.id not in self._ended:
                self._ended.add(b.id)
                events.append({"kind": "perturb_end", "pid": b.id, "type": b.kind, "t_s": round(t_s, 3)})
        act.kinds = tuple(sorted(set(kinds)))
        return act, events, configs

    def noise(self, sigma: float) -> tuple[float, float]:
        return (self.rng.gauss(0.0, sigma), self.rng.gauss(0.0, sigma)) if sigma > 0 else (0.0, 0.0)
