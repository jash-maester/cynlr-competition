"""Controller registry: ``make(name, **kw)`` (``chase/classical/INTERFACES.md``).

Names: ``echo``, ``lead``, ``poly``, ``abg``, ``kalman_ca``, ``kalman_cj``, ``imm``, ``jpf`` (lead + the deployable
junction particle filter, ``chase.classical.junction_pf``; it receives ``profile``/``tuned`` for its lead base),
``jpf_oracle_timing`` (the same fed the twin's junction time and p0; evaluation only), ``lead_sa`` / ``jpf_sa``
(stall-aware variants, ``chase.classical.stall``; lead's tuned knobs) and, lazily,
``spline`` / ``hedge`` from ``chase.classical.spline_ctrl`` / ``chase.classical.hedge`` when those modules are
importable (a parallel task builds them; they are resolved by a ``make``/``build`` function, a class named
``SplineController`` / ``HedgeController``, or any class whose ``name`` attribute equals the registry name).

Tuned knobs: ``load_tuned()`` reads ``configs/classical_tuned.yaml`` (``{name: {profile: {knob: value}}}``,
written by ``scripts/tune_filters.py``); ``make(name, profile=..., tuned=...)`` merges those under explicit kw.
"""
from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

from chase.classical.base import Controller, EchoController
from chase.classical.filters import (
    AlphaBetaGammaController,
    IMMController,
    KalmanController,
    LeadController,
    PolyController,
)

__all__ = ["BUILTIN", "LAZY", "available", "load_tuned", "make"]

REPO = Path(__file__).resolve().parents[2]
TUNED_PATH = REPO / "configs" / "classical_tuned.yaml"


def _jpf(**kw) -> Controller:
    from chase.classical.junction_pf import JunctionPFController  # lazy: it builds lead through this registry

    return JunctionPFController(**kw)


def _lead_sa(**kw) -> Controller:
    from chase.classical.stall import (
        make_lead_sa,  # lazy: stall-aware lead (receives profile/tuned: lead's knobs)
    )

    return make_lead_sa(**kw)


def _jpf_sa(**kw) -> Controller:
    from chase.classical.stall import make_jpf_sa  # lazy: stall-aware jpf on lead_sa

    return make_jpf_sa(**kw)


BUILTIN: dict[str, Callable[..., Controller]] = {
    "echo": lambda **kw: EchoController(),
    "lead": LeadController,
    "poly": PolyController,
    "abg": AlphaBetaGammaController,
    "kalman_ca": lambda **kw: KalmanController(model="ca", **kw),
    "kalman_cj": lambda **kw: KalmanController(model="cj", **kw),
    "imm": IMMController,
    "jpf": _jpf,
    "jpf_oracle_timing": lambda **kw: _jpf(oracle_timing=True, **kw),
    "lead_sa": _lead_sa,
    "jpf_sa": _jpf_sa,
}
# factories that also receive ``profile`` / ``tuned`` (jpf builds its lead base with lead's tuned knobs)
PROFILE_AWARE = {"jpf", "jpf_oracle_timing", "lead_sa", "jpf_sa"}

LAZY: dict[str, tuple[str, str]] = {
    "spline": ("chase.classical.spline_ctrl", "SplineController"),
    "hedge": ("chase.classical.hedge", "HedgeController"),
}


def _resolve_lazy(name: str) -> Callable[..., Controller] | None:
    mod_name, cls_name = LAZY[name]
    try:
        mod = importlib.import_module(mod_name)
    except ImportError:
        return None
    for fn in ("make", "build"):
        f = getattr(mod, fn, None)
        if callable(f):
            return f
    cls = getattr(mod, cls_name, None)
    if cls is None:
        for _n, obj in inspect.getmembers(mod, inspect.isclass):
            if getattr(obj, "name", None) == name and obj.__module__ == mod.__name__:
                cls = obj
                break
    return cls


def available() -> list[str]:
    """Registry names that can be instantiated right now."""
    return list(BUILTIN) + [n for n in LAZY if _resolve_lazy(n) is not None]


def load_tuned(path: str | Path | None = None) -> dict[str, dict[str, dict[str, Any]]]:
    """``{name: {profile: {knob: value}}}`` from the tuned yaml (empty dict when the file is missing)."""
    import yaml

    p = Path(path) if path is not None else TUNED_PATH
    if not p.exists():
        return {}
    with open(p) as f:
        data = yaml.safe_load(f) or {}
    return {str(k): dict(v) for k, v in data.items() if isinstance(v, dict)}


def make(name: str, profile: str | None = None, tuned: dict | str | Path | None = None, **kw) -> Controller:
    """Instantiate a controller by registry name.  ``profile`` + ``tuned`` (a dict from :func:`load_tuned`,
    a path, or ``True`` for the default file) prepend the tuned knobs for that profile; ``kw`` overrides."""
    if name in BUILTIN:
        factory = BUILTIN[name]
    elif name in LAZY:
        factory = _resolve_lazy(name)
        if factory is None:
            raise ImportError(f"controller {name!r}: module {LAZY[name][0]} is not importable (not built yet)")
    else:
        raise KeyError(f"unknown controller {name!r}; known: {sorted(BUILTIN) + sorted(LAZY)}")
    params: dict[str, Any] = {}
    if tuned is not None and profile is not None:
        table = tuned if isinstance(tuned, dict) else load_tuned(None if tuned is True else tuned)
        # A profile without its own tuned entry (e.g. the noise-sweep profiles) uses the nominal knobs: a deployed
        # client cannot know the timing it runs under, and untuned defaults would bias robustness comparisons.
        per_profile = table.get(name, {})
        params.update(per_profile.get(profile) or per_profile.get("nominal", {}) or {})
    if name in PROFILE_AWARE:
        params.setdefault("profile", profile)
        params.setdefault("tuned", tuned)
    params.update(kw)
    return factory(**params)
