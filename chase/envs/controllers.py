"""Controllers inside ``ChaseEnv`` (``chase/classical/INTERFACES.md``): one ``Controller`` per env.

* :class:`ControllerBank` drives B controllers in lock-step: ``reset`` with the (speed, size) the env configured,
  ``observe`` on every ingested packet (in arrival order, ``abs_diff`` semantics), ``command`` at each send
  instant (memoised per send instant so ``base_scale()`` may be evaluated more than once per step; envs whose
  send the env's in-flight guard withholds are *not* asked — ``set_hold`` — and repeat their previous command,
  exactly like the deployed client, which never calls ``command()`` for a withheld send), and
  ``diagnostics`` gathered into a fixed-order numeric feature block (missing / non-numeric keys -> 0).
* :func:`residual_base_from_controllers` turns a bank (or a list / factory of controllers) into a ``base_fn`` for
  ``action_mode="residual"``: the base is the controller's own command, so residual SAC can use any controller
  as its base.  The returned function carries ``.controllers`` so ``ChaseEnv`` adopts them (calls ``observe``).
"""
from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from numbers import Real
from typing import Any

import numpy as np

from chase.classical.base import Controller, ControllerConfig
from chase.envs.obs import EnvState

__all__ = ["ControllerBank", "diagnostics_features", "make_controllers", "residual_base_from_controllers"]


def make_controllers(spec, B: int) -> list[Controller]:
    """A list of B controllers, or a zero-arg factory (a class or a function) called B times -> B controllers."""
    if isinstance(spec, ControllerBank):
        ctrls = list(spec.controllers)
    elif inspect.isclass(spec) or (callable(spec) and not hasattr(spec, "command")):
        ctrls = [spec() for _ in range(B)]
    else:
        ctrls = list(spec)
    if len(ctrls) != B:
        raise ValueError(f"need one controller per env: got {len(ctrls)} for B = {B}")
    return ctrls


def _num(v) -> float:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, Real):
        return float(v)
    try:
        a = np.asarray(v, np.float64)
        return float(a.reshape(-1)[0]) if a.size == 1 else 0.0
    except (TypeError, ValueError):
        return 0.0


def diagnostics_features(controllers: Sequence[Controller], keys: Sequence[str]) -> np.ndarray:
    """(B, len(keys)) float64 of ``controller.diagnostics()[key]`` in ``keys`` order; missing -> 0, NaN -> 0."""
    out = np.zeros((len(controllers), len(keys)), np.float64)
    if not keys:
        return out
    for b, c in enumerate(controllers):
        d = c.diagnostics() or {}
        for j, k in enumerate(keys):
            if k in d:
                out[b, j] = _num(d[k])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class ControllerBank:
    """B controllers driven per env by ``ChaseEnv`` (see the module docstring)."""

    def __init__(self, spec, B: int, *, config_kw: dict[str, Any] | None = None) -> None:
        self.B = int(B)
        self.controllers: list[Controller] = make_controllers(spec, self.B)
        self.config_kw = dict(config_kw or {})
        self.cfgs: list[ControllerConfig] = []
        self._memo_t: np.ndarray | None = None
        self._memo_cmd: np.ndarray | None = None
        self.hold: np.ndarray | None = None          # bool[B]: envs whose send is withheld this step (not asked)
        self.last_out = np.zeros((self.B, 2), np.int64)
        self.n_observe = 0
        self.n_command = 0

    @property
    def names(self) -> list[str]:
        return [getattr(c, "name", type(c).__name__) for c in self.controllers]

    def reset(self, speed, size) -> None:
        speed = np.asarray(speed).reshape(self.B)
        size = np.asarray(size).reshape(self.B)
        self.cfgs = [ControllerConfig(speed=int(speed[b]), size=float(size[b]), **self.config_kw)
                     for b in range(self.B)]
        for c, cfg in zip(self.controllers, self.cfgs):
            c.reset(cfg)
        self._memo_t = self._memo_cmd = None
        self.hold = None
        self.last_out[:] = 0
        self.n_observe = self.n_command = 0

    def set_hold(self, hold) -> None:
        """Envs (bool[B], or None = none) whose next send is withheld: ``command`` repeats their last output
        without calling the controller (so its own command log / delay estimator never sees a phantom send)."""
        h = None if hold is None else np.asarray(hold, bool).reshape(self.B).copy()
        if h is not None and not h.any():
            h = None
        self.hold = h
        self._memo_t = None

    def observe(self, t, gx, gy, diff, ex, ey, mask=None) -> None:
        """One packet per masked env; ``diff`` (B, 2) already in ``abs_diff`` semantics."""
        e = range(self.B) if mask is None else np.flatnonzero(np.asarray(mask, bool)).tolist()
        for b in e:
            self.controllers[b].observe(int(t[b]), int(gx[b]), int(gy[b]), int(diff[b, 0]), int(diff[b, 1]),
                                        bool(ex[b]), bool(ey[b]))
            self.n_observe += 1
        self._memo_t = None  # new information: a later command() at the same instant may differ

    def command(self, t_send) -> np.ndarray:
        """(B, 2) int64 blue top-left from every controller at its send instant (memoised per instant)."""
        t_send = np.asarray(t_send, np.int64).reshape(self.B)
        if self._memo_t is not None and self._memo_cmd is not None and np.array_equal(self._memo_t, t_send):
            return self._memo_cmd.copy()
        out = self.last_out.copy()
        hold = self.hold
        for b, c in enumerate(self.controllers):
            if hold is not None and hold[b]:
                continue
            x, y = c.command(int(t_send[b]))
            out[b] = (round(float(x)), round(float(y)))
            self.n_command += 1
        self.last_out = out.copy()
        self._memo_t, self._memo_cmd = t_send.copy(), out
        return out.copy()

    def diagnostics(self, keys: Sequence[str]) -> np.ndarray:
        return diagnostics_features(self.controllers, keys)

    def mean_diagnostics(self) -> dict[str, float]:
        """Mean over envs of every numeric diagnostics value (for eval tables)."""
        acc: dict[str, list[float]] = {}
        for c in self.controllers:
            for k, v in (c.diagnostics() or {}).items():
                if isinstance(v, (Real, np.number)):
                    acc.setdefault(k, []).append(_num(v))
        return {k: float(np.nanmean(v)) for k, v in acc.items()}


def residual_base_from_controllers(controllers, B: int | None = None) -> Callable[[EnvState], np.ndarray]:
    """``base_fn(state) -> (B, 2)`` = each controller's ``command(state.t_send[b])``.

    ``controllers`` is a :class:`ControllerBank`, a list of controllers, or a zero-arg factory (``B`` needed for
    a factory).  The returned function carries ``.bank`` / ``.controllers`` so that ``ChaseEnv(base_fn=...)``
    adopts them and feeds them every packet.
    """
    if isinstance(controllers, ControllerBank):
        bank = controllers
    else:
        if B is None:
            if inspect.isclass(controllers) or (callable(controllers) and not hasattr(controllers, "command")):
                raise ValueError("residual_base_from_controllers: pass B for a factory")
            B = len(list(controllers))
        bank = ControllerBank(controllers, B)

    def base_fn(st: EnvState) -> np.ndarray:
        return bank.command(st.t_send).astype(np.float64)

    base_fn.bank = bank  # type: ignore[attr-defined]
    base_fn.controllers = bank.controllers  # type: ignore[attr-defined]
    return base_fn
