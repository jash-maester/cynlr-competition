"""SIM-4 — timing / noise model parameters of the digital twin.

A *profile* (``configs/sim_profiles.yaml``) maps every :class:`TimingParams` field to one of

* a scalar                      -> used as-is,
* a ``[lo, hi]`` pair           -> sampled uniformly per episode (integers for integer fields),
* a bool                        -> used as-is,
* ``[true, false]``             -> fair coin flip per episode.

Times are milliseconds unless the field name says otherwise (``obs_noise_sigma`` is px, ``*_prob`` / ``*_p`` are
per-event probabilities).  :func:`sample_timing` draws one :class:`TimingParams` per episode; :class:`VecTwin`
(``core.py``) converts a list of them into per-env arrays with :func:`timing_to_arrays`.

Keys listed in :data:`PROFILE_EXTRA_KEYS` are not timing parameters; they are read by ``VecTwin`` directly
(``pane_random``: randomise the pane size within the spec range, ``fixed_phase``: all clocks start at phase 0).
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml

PROFILE_EXTRA_KEYS = frozenset({"description", "pane_random", "fixed_phase"})


@dataclass
class TimingParams:
    # UI loop (green tick + scoring)
    ui_tick: float                # ms, mean tick period
    ui_jitter_sigma: float        # ms, Gaussian jitter per tick
    stall_prob: float             # per tick: probability that the next tick is delayed by a stall
    stall_min: float              # ms, stall duration U[stall_min, stall_max]
    stall_max: float
    junction_extra_ticks: int     # tick periods between the end-of-path tick and the first tick of the next path
    # TX loop (packets)
    tx_period: float              # ms
    tx_jitter_sigma: float        # ms
    tx_snapshot_refresh: float    # ms; the packet carries the *previous* snapshot
    # RX loop (commands)
    rx_apply_floor: float         # ms between two command applications
    rx_idle_timeout: float        # ms without a header -> idle event
    rx_idle_jump: bool            # idle event moves blue to (0,0)
    # network + client
    net_one_way_median: float     # ms, log-normal one-way delay (both directions)
    net_one_way_log_sigma: float  # sigma of log(delay)
    client_compute: float         # ms, packet arrival -> command send (added by the caller, see VecTwin.client_delay_us)
    client_spike_prob: float      # per command
    client_spike_ms: float        # ms added on a spike (GC etc.)
    # packet effects
    obs_drop_p: float             # observation packet never delivered
    obs_dup_p: float              # observation packet delivered twice
    cmd_drop_p: float             # command never applied
    obs_noise_sigma: float        # px, rounded Gaussian noise on the reported green
    # semantics toggles (unknowns in re/SPEC.md)
    strict_cmp: bool              # scoring '>' (True) vs '>='
    end_test_strict: bool         # end of path when idx > last (True) vs idx >= last
    obs_abs_diff: bool            # packet bytes 8-15 = |diff| (True) vs blue position
    tcp_speed_regenerates: bool   # a TCP 'C' speed change also changes N (of the next path)


INT_FIELDS = frozenset({"junction_extra_ticks"})
BOOL_FIELDS = frozenset(f.name for f in fields(TimingParams) if f.type == "bool")
FIELD_NAMES = tuple(f.name for f in fields(TimingParams))


def _sample_value(rng: np.random.Generator, name: str, v):
    """One profile entry -> one concrete value (see the module docstring for the grammar)."""
    if name in BOOL_FIELDS:
        if isinstance(v, bool):
            return v
        if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, bool) for x in v):
            return bool(v[0]) if v[0] == v[1] else bool(rng.random() < 0.5)
        raise ValueError(f"profile key {name!r}: expected bool or [true, false], got {v!r}")
    if isinstance(v, bool):
        raise TypeError(f"profile key {name!r}: expected a number or [lo, hi], got a bool")
    if isinstance(v, (int, float)):
        return int(v) if name in INT_FIELDS else float(v)
    if isinstance(v, (list, tuple)) and len(v) == 2:
        lo, hi = float(v[0]), float(v[1])
        if hi < lo:
            raise ValueError(f"profile key {name!r}: range [{lo}, {hi}] is inverted")
        if name in INT_FIELDS:
            return int(rng.integers(int(lo), int(hi) + 1))
        return float(lo if hi == lo else rng.uniform(lo, hi))
    raise ValueError(f"profile key {name!r}: expected scalar or [lo, hi], got {v!r}")


def sample_timing(rng: np.random.Generator, profile: dict) -> TimingParams:
    """Draw one episode's :class:`TimingParams` from a profile dict (all fields required)."""
    unknown = set(profile) - set(FIELD_NAMES) - PROFILE_EXTRA_KEYS
    if unknown:
        raise KeyError(f"unknown profile keys: {sorted(unknown)}")
    missing = [k for k in FIELD_NAMES if k not in profile]
    if missing:
        raise KeyError(f"profile is missing keys: {missing}")
    values = {k: _sample_value(rng, k, profile[k]) for k in FIELD_NAMES}
    tp = TimingParams(**values)
    tp.stall_max = max(tp.stall_max, tp.stall_min)
    return tp


def load_profiles(path: str | Path = "configs/sim_profiles.yaml") -> dict[str, dict]:
    """Load all named profiles.  Values are returned as-is (scalars / ranges / bools)."""
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path}: expected a mapping of profile name -> profile dict")
    return {name: dict(p) for name, p in data.items()}


def timing_to_arrays(params: list[TimingParams]) -> dict[str, np.ndarray]:
    """List of per-env TimingParams -> dict of per-env arrays (float64 / int64 / bool)."""
    out: dict[str, np.ndarray] = {}
    for name in FIELD_NAMES:
        col = [getattr(p, name) for p in params]
        if name in BOOL_FIELDS:
            out[name] = np.asarray(col, dtype=bool)
        elif name in INT_FIELDS:
            out[name] = np.asarray(col, dtype=np.int64)
        else:
            out[name] = np.asarray(col, dtype=np.float64)
    return out
