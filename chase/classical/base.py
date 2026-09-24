"""Controller interface (WF-3a, ``chase/classical/INTERFACES.md``) + the trivial ``EchoController``.

A controller is a pure client-side object: it sees only what the real app sends (packets, via ``observe``) and
decides the blue top-left to send (``command``).  It is driven either per packet or on a command clock, so
``command(t_us)`` must work when called between packets.  Timestamps are client-clock microseconds.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from chase.sim import bounds

__all__ = ["BLUE_SIZE", "Controller", "ControllerConfig", "EchoController"]

BLUE_SIZE = 20  # Sb, the fixed blue button size (re/SPEC.md section 3)


@dataclass
class ControllerConfig:
    speed: int                  # the Speed setting we believe the app has (may not equal the true N!)
    size: float                 # Size % we set via 'C' (trusted: Sg = round_half_even(0.56 * size))
    pane_w_guess: int = 1520
    pane_h_guess: int = 1170
    tick_ms_guess: float = 5.5
    snapshot_ms_guess: float = 36.0
    obs_mode: str = "abs_diff"  # or "blue_pos"; the backend auto-detects and passes it

    @property
    def sg(self) -> int:
        return int(bounds.green_size(self.size))


@runtime_checkable
class Controller(Protocol):
    name: str

    def reset(self, cfg: ControllerConfig) -> None: ...

    def observe(self, t_us: int, gx: int, gy: int, f8: int, f9: int, ex: bool, ey: bool) -> None:
        """Every packet, in arrival order (``f8``/``f9`` in the semantics of ``cfg.obs_mode``)."""
        ...

    def command(self, t_us: int) -> tuple[int, int]:
        """Blue TOP-LEFT to send now (may be called between packets)."""
        ...

    def diagnostics(self) -> dict:
        """Estimates for logging / obs features (n_hat, tick_ms_hat, phase_hat, d_hat_ms, ...); numeric values."""
        ...


class EchoController:
    """Send the newest reported green + (Sg - Sb): the blue that would be on target if the green stood still."""

    name = "echo"

    def __init__(self) -> None:
        self.cfg: ControllerConfig | None = None
        self.green: tuple[int, int] = (0, 0)
        self.t_last_us: int = 0
        self.n_packets: int = 0

    def reset(self, cfg: ControllerConfig) -> None:
        self.cfg = cfg
        self.green = (0, 0)
        self.t_last_us = 0
        self.n_packets = 0

    def observe(self, t_us: int, gx: int, gy: int, f8: int, f9: int, ex: bool, ey: bool) -> None:
        self.green = (int(gx), int(gy))
        self.t_last_us = int(t_us)
        self.n_packets += 1

    def command(self, t_us: int) -> tuple[int, int]:
        off = (self.cfg.sg if self.cfg is not None else BLUE_SIZE) - BLUE_SIZE
        return self.green[0] + off, self.green[1] + off

    def diagnostics(self) -> dict:
        return {"n_packets": self.n_packets, "t_last_us": self.t_last_us,
                "base_x": self.green[0], "base_y": self.green[1]}
