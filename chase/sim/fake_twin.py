"""FakeTwin: a minimal TwinLike used by the stub server tests and as the CLI fallback.

It is *not* the digital twin (see chase/sim/core.py): the green dot moves on a straight line (bouncing
inside the clip box) or on a circle at a fixed pixel speed per UI tick; scoring uses the SPEC §3 box;
the packet green is the stale TX snapshot (previous 36 ms snapshot) while the flags are fresh.
Everything the stub server needs (advance_to / apply_command / apply_config / packet_fields /
next_tx_time_us) is here, plus bookkeeping (`commands`, `raw_commands`, `configs`) for round-trip tests.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Protocol, runtime_checkable

_SPEC_PATH = Path(__file__).resolve().parents[2] / "configs" / "spec.yaml"

# Fallbacks mirror configs/spec.yaml; _spec_constants() prefers the file when it is readable.
_FALLBACK = {
    "pane_w": 1520, "pane_h": 1170, "blue_size": 20, "green_size_per_pct": 0.56, "clamp_margin": 28,
    "size_coeff": 0.1, "speed_coeff": 56.0, "speed_offset": 100.0, "speed_span": 400.0, "divisor": 2.5,
    "speed_range": (100, 500), "size_range": (10.0, 100.0), "speed_default": 200, "size_default": 50.2556,
    "ui_tick_ms": 5.5, "tx_period_ms": 6.5, "tx_snapshot_refresh_ms": 36.0,
}


def _spec_constants(path: Path = _SPEC_PATH) -> dict:
    c = dict(_FALLBACK)
    try:
        import yaml

        spec = yaml.safe_load(path.read_text())
        g, s, t, p = spec["geometry"], spec["scoring"], spec["timing_ms"], spec["path"]
        c.update(
            pane_w=g["pane_w"]["value"], pane_h=g["pane_h"]["value"], blue_size=g["blue_size"]["value"],
            green_size_per_pct=g["green_size_per_pct"]["value"], clamp_margin=g["clamp_margin"]["value"],
            size_coeff=s["size_coeff"]["value"], speed_coeff=s["speed_coeff"]["value"],
            speed_offset=s["speed_offset"]["value"], speed_span=s["speed_span"]["value"],
            divisor=s["divisor"]["value"], speed_range=tuple(p["speed_range"]["value"]),
            size_range=tuple(p["size_range"]["value"]), speed_default=p["speed_default"]["value"],
            size_default=p["size_default"]["value"], ui_tick_ms=t["ui_tick"]["value"],
            tx_period_ms=t["tx_period"]["value"], tx_snapshot_refresh_ms=t["tx_snapshot_refresh"]["value"],
        )
    except Exception as e:  # noqa: BLE001 - the fake twin must work without configs/ (e.g. packaged tests)
        logging.getLogger(__name__).debug("spec.yaml not used (%s); FakeTwin falls back to built-in constants", e)
    return c


@runtime_checkable
class TwinLike(Protocol):
    """What the stub server needs from a twin (chase/sim/INTERFACES.md)."""

    def advance_to(self, t_us: int) -> None: ...
    def apply_command(self, x: int, y: int) -> None: ...
    def apply_config(self, speed: int, size: float) -> None: ...
    def packet_fields(self) -> tuple[int, int, int, int, bool, bool]: ...
    @property
    def next_tx_time_us(self) -> int: ...


def round_half_even(v: float) -> int:
    return round(v)  # Python's round is banker's rounding, like LabVIEW's To I32


class FakeTwin:
    """Straight-line / circular green with SPEC-shaped scoring and a stale packet snapshot."""

    def __init__(
        self,
        *,
        motion: str = "line",
        px_per_tick: float = 2.0,
        speed: int | None = None,
        size: float | None = None,
        pane_w: int | None = None,
        pane_h: int | None = None,
        ui_tick_us: int | None = None,
        tx_period_us: int | None = None,
        snapshot_refresh_us: int | None = None,
        obs_abs_diff: bool = True,
        strict: bool = True,
        spec: dict | None = None,
        start: tuple[float, float] | None = None,
        direction: tuple[float, float] = (1.0, 0.6),
        circle_radius: float = 200.0,
    ) -> None:
        c = dict(spec) if spec is not None else _spec_constants()
        self.c = c
        self.pane_w = int(pane_w if pane_w is not None else c["pane_w"])
        self.pane_h = int(pane_h if pane_h is not None else c["pane_h"])
        m = int(c["clamp_margin"])
        self.box = (m, m, self.pane_w - m, self.pane_h - m)  # L, T, R, B (upper exclusive)
        self.sb = int(c["blue_size"])
        self.motion = motion
        self.px_per_tick = float(px_per_tick)
        self.obs_abs_diff = bool(obs_abs_diff)
        self.strict = bool(strict)
        self.ui_tick_us = int(ui_tick_us if ui_tick_us is not None else c["ui_tick_ms"] * 1000)
        self.tx_period_us = int(tx_period_us if tx_period_us is not None else c["tx_period_ms"] * 1000)
        self.snapshot_refresh_us = int(
            snapshot_refresh_us if snapshot_refresh_us is not None else c["tx_snapshot_refresh_ms"] * 1000
        )
        self.speed = int(speed if speed is not None else c["speed_default"])
        self.size = float(size if size is not None else c["size_default"])
        self.sg = 0
        self.tol = 0.0
        self._recompute_geometry()

        cx, cy = self.pane_w / 2, self.pane_h / 2
        self.green = list(start) if start is not None else [cx, cy]
        n = math.hypot(*direction) or 1.0
        self.vel = [direction[0] / n * self.px_per_tick, direction[1] / n * self.px_per_tick]
        self.circle_radius = float(circle_radius)
        self.circle_center = (cx, cy)
        self.phase = 0.0
        self.blue = [0, 0]  # top-left, as written by the app before any command
        self.ex = self.ey = False
        self.err_cnt = 0
        self.ticks = 0

        self.t_now_us = 0
        self._next_tick_us = self.ui_tick_us
        self._next_snap_us = self.snapshot_refresh_us
        self._next_tx_us = 0
        g = self.green_int
        self.snap_cur = g
        self.snap_prev = g

        self.commands: list[tuple[int, int, int]] = []  # (t_us, x, y) as applied (clamped)
        self.raw_commands: list[tuple[int, int, int]] = []  # (t_us, x, y) as received
        self.configs: list[tuple[int, int, float]] = []
        self.packets_sent = 0

    # ---- geometry / scoring -------------------------------------------------------------------
    def _recompute_geometry(self) -> None:
        c = self.c
        self.sg = round_half_even(c["green_size_per_pct"] * self.size)
        self.tol = (
            c["size_coeff"] * self.size
            + c["speed_coeff"] * (1.0 - (self.speed - c["speed_offset"]) / c["speed_span"])
        ) / c["divisor"]

    @property
    def green_int(self) -> tuple[int, int]:
        return round_half_even(self.green[0]), round_half_even(self.green[1])

    def clamp(self, x: int, y: int) -> tuple[int, int]:
        L, T, R, B = self.box
        return min(max(int(x), L), R - 1), min(max(int(y), T), B - 1)

    def _score(self) -> None:
        gx, gy = self.green_int
        dx = abs((gx + self.sg) / 2 - (self.blue[0] + self.sb) / 2)
        dy = abs((gy + self.sg) / 2 - (self.blue[1] + self.sb) / 2)
        if self.strict:
            self.ex, self.ey = dx > self.tol, dy > self.tol
        else:
            self.ex, self.ey = dx >= self.tol, dy >= self.tol
        self.err_cnt += int(self.ex or self.ey)
        self.ticks += 1

    def _move(self) -> None:
        L, T, R, B = self.box
        if self.motion == "circle":
            self.phase += self.px_per_tick / max(self.circle_radius, 1.0)
            self.green[0] = self.circle_center[0] + self.circle_radius * math.cos(self.phase)
            self.green[1] = self.circle_center[1] + self.circle_radius * math.sin(self.phase)
        else:
            for i, (lo, hi) in enumerate(((L, R - self.sg), (T, B - self.sg))):
                self.green[i] += self.vel[i]
                if self.green[i] < lo:
                    self.green[i] = lo + (lo - self.green[i])
                    self.vel[i] = -self.vel[i]
                elif self.green[i] > hi:
                    self.green[i] = hi - (self.green[i] - hi)
                    self.vel[i] = -self.vel[i]

    def _tick(self) -> None:
        self._move()
        self._score()

    def error_pct(self) -> float:
        return 100.0 * self.err_cnt / self.ticks if self.ticks else 0.0

    # ---- TwinLike -----------------------------------------------------------------------------
    def advance_to(self, t_us: int) -> None:
        t_us = int(t_us)
        while True:
            nxt = min(self._next_tick_us, self._next_snap_us)
            if nxt > t_us:
                break
            if self._next_tick_us <= self._next_snap_us:
                self._tick()
                self._next_tick_us += self.ui_tick_us
            else:
                self.snap_prev = self.snap_cur
                self.snap_cur = self.green_int
                self._next_snap_us += self.snapshot_refresh_us
        self.t_now_us = max(self.t_now_us, t_us)

    def apply_command(self, x: int, y: int) -> None:
        self.raw_commands.append((self.t_now_us, int(x), int(y)))
        cx, cy = self.clamp(x, y)
        self.blue = [cx, cy]
        self.commands.append((self.t_now_us, cx, cy))

    def apply_config(self, speed: int, size: float) -> None:
        lo, hi = self.c["speed_range"]
        self.speed = min(max(int(speed), int(lo)), int(hi))
        lo, hi = self.c["size_range"]
        self.size = min(max(float(size), float(lo)), float(hi))
        self._recompute_geometry()
        self.configs.append((self.t_now_us, self.speed, self.size))

    def packet_fields(self) -> tuple[int, int, int, int, bool, bool]:
        gx, gy = self.snap_prev
        if self.obs_abs_diff:
            f8, f9 = abs(gx - self.blue[0]), abs(gy - self.blue[1])
        else:
            f8, f9 = self.blue[0], self.blue[1]
        self.packets_sent += 1
        self._next_tx_us = self.t_now_us + self.tx_period_us
        return gx, gy, f8, f9, bool(self.ex), bool(self.ey)

    @property
    def next_tx_time_us(self) -> int:
        return self._next_tx_us
