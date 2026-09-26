"""Blend-gate SAC on jpf (``env.action_mode: blend``; chase/rl/NOTES_blend.md).

Per step the base controller (jpf) produces its command ``c_jpf`` and, from the same ``command()`` call, the command
its internal ``lead`` would have sent, ``c_lead`` (``JunctionPFController.lead_cmd`` with ``expose_lead``; equal
to ``c_jpf`` outside jpf's junction window, and for bases without a ``lead_cmd`` such as ``lead`` itself).  With
the policy action ``a = (a_x, a_y, a_g)`` in [-1, 1]^3::

    g   = min(1, 1 + a_g)                     in [0, 1]   (a_g >= 0 -> g = 1: pure jpf)
    cmd = round(c_lead + g (c_jpf - c_lead) + (a_x, a_y) * scale_mult * 2T), clipped to the env's clip box
          (inset near edge, far edge ``ChaseEnv.clip_hi()``: grown with the observed green extremes)

so a zero-initialised actor (deterministic a = 0) sends exactly jpf's commands, and g = 0 with a zero residual
sends lead's.  ``scale_mult`` lives in the env spec (``env.blend.scale_mult``) and is applied here, not by the
trainer, so every consumer of ``build_env`` (training, ``scripts/evaluate.py``) maps actions identically.

Implementation: the env runs as ``action_mode="residual"`` over the jpf bank (so every residual code path —
guard ack source, window-aware shaping, feature blocks — is unchanged) and :func:`install_blend` hooks the
instance: ``act_dim = 3``, ``command_from_action`` replaced by the blend mapping, ``step`` adds ``info["blend_g"]``
(per env g of this step's command), ``info["blend_in_window"]`` (jpf reported ``jpf_in_window`` for it) and
``info["blend_lead"]`` / ``info["blend_jpf"]`` (c_lead / c_jpf of it).
:func:`chase.rl.residual.sync_base_commands` is installed *after* this hook, so the delay estimator(s) still log the
command actually sent.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["BlendConfig", "blend_command", "gate_from_action", "install_blend", "lead_commands"]


@dataclass
class BlendConfig:
    scale_mult: float = 0.5          # residual scale = scale_mult * 2T (as residual.scale_mult for residual SAC)
    window_diag_key: str = "jpf_in_window"

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> BlendConfig:
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def gate_from_action(a_g) -> np.ndarray:
    """g = min(1, 1 + a_g), with a_g clipped to [-1, 1] -> g in [0, 1]."""
    return np.minimum(1.0, 1.0 + np.clip(np.asarray(a_g, np.float64), -1.0, 1.0))


def blend_command(c_lead, c_jpf, action, two_t, scale_mult: float, box_lo, box_hi
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (cmd int32 (B, 2), blended base float64 (B, 2), g (B,)).  ``action`` (B, 3) is clipped to [-1, 1]."""
    a = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
    c_lead = np.asarray(c_lead, np.float64)
    c_jpf = np.asarray(c_jpf, np.float64)
    g = gate_from_action(a[:, 2])
    base = c_lead + g[:, None] * (c_jpf - c_lead)
    scale = float(scale_mult) * np.asarray(two_t, np.float64).reshape(-1)
    cmd = np.rint(base + a[:, :2] * scale[:, None]).astype(np.int64)
    cmd = np.clip(cmd, box_lo, box_hi).astype(np.int32)
    return cmd, base, g


def lead_commands(bank, c_jpf: np.ndarray) -> np.ndarray:
    """(B, 2) float64: every controller's ``lead_cmd`` from its last ``command()`` (``c_jpf`` where there is none:
    a base without an internal lead, or a controller the guard held this step, which sends its last command)."""
    out = np.asarray(c_jpf, np.float64).copy()
    hold = getattr(bank, "hold", None)
    for b, c in enumerate(bank.controllers):
        lc = getattr(c, "lead_cmd", None)
        if lc is None or (hold is not None and hold[b]):
            continue
        out[b] = (float(lc[0]), float(lc[1]))
    return out


def install_blend(env, cfg: BlendConfig | dict | None = None) -> None:
    """Turn a residual-mode ``ChaseEnv`` over a controller bank into the blend-gate env (module doc)."""
    bc = cfg if isinstance(cfg, BlendConfig) else BlendConfig.from_dict(cfg)
    if env.action_mode != "residual" or env.bank is None:
        raise ValueError("install_blend needs a residual-mode ChaseEnv with a controller bank (base_fn from controllers)")
    if getattr(env, "_blend_hooked", False):
        return
    if getattr(env, "_base_sync_hooked", False):
        raise RuntimeError("install_blend must run before sync_base_commands (the sync must see the blended command)")
    bank = env.bank
    for c in bank.controllers:
        if hasattr(c, "expose_lead"):
            c.expose_lead = True
    B = env.B
    env.act_dim = 3
    env.blend_cfg = bc
    env.blend_g = np.ones(B)
    env.blend_in_window = np.zeros(B, bool)
    env.blend_lead = np.zeros((B, 2))
    env.blend_jpf = np.zeros((B, 2))
    key = bc.window_diag_key

    def command_from_action(action):
        if action is None:
            a = np.zeros((B, 3))
        else:
            a = np.clip(np.asarray(action, np.float64).reshape(B, 3), -1.0, 1.0)
        c_jpf, two_t = env.base_scale()                     # residual: (bank command, 2T); memoised per instant
        c_lead = lead_commands(bank, c_jpf)
        # far edge grown with the observed green extremes (ChaseEnv.clip_hi; the fixed nominal edge pinned blue on
        # wider panes: chase/envs/NOTES_harsh_anomaly.md)
        cmd, base, g = blend_command(c_lead, c_jpf, a, two_t, bc.scale_mult, env.box_lo, env.clip_hi())
        if not env.send_ok.all():
            cmd = np.where(env.send_ok[:, None], cmd, env.last_cmd).astype(np.int32)
        env.blend_g = g
        env.blend_lead = c_lead
        env.blend_jpf = np.asarray(c_jpf, np.float64).copy()
        env.blend_in_window = bank.diagnostics([key])[:, 0] > 0.5
        return cmd, base, bc.scale_mult * two_t, np.zeros(B, bool)

    orig_step = env.step

    def step(action=None):
        out = orig_step(action)
        info = out[4]
        info["blend_g"] = env.blend_g.copy()
        info["blend_in_window"] = env.blend_in_window.copy()
        info["blend_lead"] = env.blend_lead.copy()   # c_lead of this step's command (before the box clip)
        info["blend_jpf"] = env.blend_jpf.copy()     # c_jpf of this step's command (before the box clip)
        return out

    env.command_from_action = command_from_action
    env.step = step
    env._blend_hooked = True
