"""Scoring of the Chase-the-Dot app — per-UI-tick bounds test (re/SPEC.md §3, re/traces/L2.md §3).

Per axis, on every UI tick:

    g' = (Pg + Sg) / 2 ;  b' = (Pb + Sb) / 2 ;  D = |g' - b'|
    T  = (size_coeff*Size% + speed_coeff*(1 - (Speed - speed_offset)/speed_span)) / divisor
    e  = D > T   (strict, nominal)   or   D >= T   (❓ strictness, randomised)
    Err_cnt += e.x | e.y ;  ticks += 1 ;  Error % = 100 * Err_cnt / ticks   (both reset at every path end)

Sg = round_half_even(0.56 * Size%) (Button Size is an I32 property), Sb = 20.  The target blue top-left is
Pb* = Pg + Sg - Sb with tolerance ±2T on Pb.  All functions broadcast over a batch: positions are (..., 2),
per-env scalars are (...,) and are expanded over the last axis.  Constants come from `configs/spec.yaml`
(`scoring` section) as a dict; entries may be `{value, tag}` dicts or bare numbers.
"""
from __future__ import annotations

import numpy as np

from chase.sim.path import round_half_even

# Fallback coefficients mirror configs/spec.yaml (geometry.green_size_per_pct, geometry.blue_size); callers that
# hold the spec dict should pass its values explicitly.
GREEN_SIZE_PER_PCT = 0.56
BLUE_SIZE = 20


def _val(x):
    return x["value"] if isinstance(x, dict) else x


def _per_axis(v, ref: np.ndarray) -> np.ndarray:
    """Expand a per-env quantity (shape ref.shape[:-1]) so it broadcasts against (..., 2) positions."""
    a = np.asarray(v)
    if a.ndim == ref.ndim - 1 and a.shape == ref.shape[:-1]:
        a = a[..., None]
    return a


def tolerance(speed, size_pct, c: dict):
    """T per axis (same for x and y).  `c` = spec['scoring'].  Scalars in -> float out; arrays broadcast."""
    speed = np.asarray(speed, dtype=np.float64)
    size = np.asarray(size_pct, dtype=np.float64)
    size_coeff, speed_coeff = float(_val(c["size_coeff"])), float(_val(c["speed_coeff"]))
    speed_offset, speed_span = float(_val(c["speed_offset"])), float(_val(c["speed_span"]))
    divisor = float(_val(c["divisor"]))
    # L2: ( 56 * (1 - (Speed - 100)/400) + 0.1 * Size ) / 2.5
    t = (speed_coeff * (1.0 - (speed - speed_offset) / speed_span) + size_coeff * size) / divisor
    return float(t) if t.ndim == 0 else t


def green_size(size_pct, per_pct: float = GREEN_SIZE_PER_PCT):
    """Sg = round_half_even(0.56 * Size%) as int32 (int for a scalar)."""
    s = round_half_even(per_pct * np.asarray(size_pct, dtype=np.float64))
    return int(s) if s.ndim == 0 else s


def target_blue(pg, sg, sb: int = BLUE_SIZE) -> np.ndarray:
    """Ideal blue top-left Pb* = Pg + Sg - Sb, int32, broadcast over (..., 2)."""
    pg = np.asarray(pg, dtype=np.int64)
    out = pg + _per_axis(sg, pg).astype(np.int64) - _per_axis(sb, pg).astype(np.int64)
    return out.astype(np.int32)


def flags(pg, pb, sg, sb, T, strict: bool = True):
    """Per-axis error flags (ex, ey) as bool arrays of shape pg.shape[:-1].

    |(Pg + Sg)/2 - (Pb + Sb)/2| > T  (strict)  or  >= T (non-strict).  The integer adds happen in I32 like
    the app (cluster Add), the halving and the difference in float64.
    """
    pg = np.asarray(pg)
    pb = np.asarray(pb)
    sg_a = _per_axis(sg, pg)
    sb_a = _per_axis(sb, pb)
    cg = (pg.astype(np.int64) + sg_a) / 2.0
    cb = (pb.astype(np.int64) + sb_a) / 2.0
    d = np.abs(cg - cb)
    t = _per_axis(T, pg)
    e = d > t if strict else d >= t
    return e[..., 0], e[..., 1]


def inside(pg, pb, sg, sb, T, strict: bool = True) -> np.ndarray:
    """Convenience: True where neither axis is flagged."""
    ex, ey = flags(pg, pb, sg, sb, T, strict)
    return ~(ex | ey)


class PathScore:
    """Per-env Err_cnt / ticks of the current path (S.Err_cnt and S."++" in the app)."""

    def __init__(self, B: int):
        self.B = int(B)
        self.err_cnt = np.zeros(self.B, dtype=np.int64)
        self.ticks = np.zeros(self.B, dtype=np.int64)

    def tick(self, err_mask, active=None) -> None:
        """One UI tick: ticks += 1 for every env in `active` (default all), err_cnt += 1 where `err_mask`."""
        err = np.asarray(err_mask, dtype=bool)
        if err.shape != (self.B,):
            raise ValueError(f"err_mask must have shape ({self.B},)")
        if active is None:
            self.ticks += 1
            self.err_cnt += err
        else:
            act = np.asarray(active, dtype=bool)
            self.ticks += act
            self.err_cnt += err & act

    def reset(self, mask=None) -> None:
        """End of path (or reversal in Learning mode): counters back to zero for the masked envs."""
        if mask is None:
            self.err_cnt[:] = 0
            self.ticks[:] = 0
        else:
            m = np.asarray(mask, dtype=bool)
            self.err_cnt[m] = 0
            self.ticks[m] = 0

    def error_pct(self) -> np.ndarray:
        """Error % = 100 * Err_cnt / ticks (0 before the first tick), float64[B]."""
        return 100.0 * self.err_cnt / np.maximum(self.ticks, 1)
