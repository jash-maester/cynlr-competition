"""Optional extra observation features for the Chase policies (RS-1): active sensing inputs.

The stale snapshot cannot show a new path for ~20 ticks after a junction; the only *fresh* per-packet information
is the pair of flags ``ex`` / ``ey`` (is the blue outside the box on that axis right now).  The base observation
carries only the newest flags and a 10-packet flagged fraction, so this module adds

* **flag history**: the last ``history`` packets' ``ex`` and ``ey`` (newest first, 0/1, 0 before any packet),
* **transition ages**: time since the last 0->1 / 1->0 transition of ``ex`` and of ``ey`` (units of 100 ms,
  clipped at ``age_clip``) plus the number of packets in the current run of each flag (/ ``history``),
* **base diagnostics** (residual mode): selected ``controller.diagnostics()`` values of the base controller,
  each divided by its own scale so the values stay O(1) (``DIAG_SCALES``; unknown keys are divided by 1),
* **base lead** (residual mode): the base controller's command relative to the on-target-for-a-still-green
  position, ``(base - green - (Sg - 20)) / v_ref``, i.e. how far ahead the base is aiming, in snapshot units.

Flags arrive per *packet* while ``extra_features`` is evaluated once per env *step* (0, 1 or 2 packets on the
command clock), so :meth:`ExtraFeatures.attach` wraps ``env.obs_builder.on_packet`` / ``reset`` on the env
*instance* to record every packet.  ``chase/envs`` is not modified (an ``on_packet`` hook in ``ObsBuilder`` would
be the clean env-side change; see ``NOTES_residual.md``).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from chase.envs.obs import EnvState

__all__ = ["DEFAULT_DIAG_KEYS", "DIAG_SCALES", "ExtraFeatures", "FeatureConfig"]

US_PER_100MS = 100_000.0
BLUE_SIZE = 20

# scale (divisor) per diagnostics key so the raw values are O(1) before the running normaliser sees them
DIAG_SCALES: dict[str, float] = {
    "d_hat_ms": 10.0, "d_sigma_ms": 10.0, "horizon_ms": 100.0, "sigma_x": 10.0, "sigma_y": 10.0,
    "v_hat_x": 1.0, "v_hat_y": 1.0, "junction_age_ms": 1000.0, "inflight": 1.0, "d_consistent": 1.0,
    "refresh_ms_hat": 100.0, "sigma_noise_hat": 1.0, "send_interval_ms": 10.0, "n_pred_samples": 10.0,
}
DIAG_CLIPS: dict[str, float] = {"junction_age_ms": 5.0}  # after scaling (1e6 ms "never" -> 5)
DEFAULT_DIAG_KEYS: tuple[str, ...] = (
    "d_hat_ms", "d_sigma_ms", "horizon_ms", "sigma_x", "sigma_y", "v_hat_x", "v_hat_y", "junction_age_ms",
    "inflight", "d_consistent",
)


@dataclass
class FeatureConfig:
    flag_history: int = 16            # packets of ex/ey history (0 disables)
    transitions: bool = True          # ages of the last ex/ey transitions + current run lengths
    age_clip: float = 20.0            # transition ages clipped at this many 100 ms units (2 s)
    base_diag: list[str] = field(default_factory=lambda: list(DEFAULT_DIAG_KEYS))  # [] disables
    base_lead: bool = True            # (base - green - (Sg - 20)) / v_ref (needs a controller bank)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> FeatureConfig:
        d = dict(d or {})
        if "base_diag" in d and d["base_diag"] is None:
            d["base_diag"] = []
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class ExtraFeatures:
    """``extra_features(state) -> (B, dim)`` hook for :class:`chase.envs.chase_env.ChaseEnv` (see module doc).

    Build it with the env's ``B``, pass ``extra_features=feat, extra_dim=feat.dim`` to the env, then
    ``feat.attach(env)`` **before** ``env.reset``.  ``bank`` features are silently zero when the env has no
    controller bank (pure / gate modes) unless ``base_lead`` / ``base_diag`` were requested explicitly and
    ``strict=True``.
    """

    def __init__(self, B: int, cfg: FeatureConfig | dict | None = None, *, strict: bool = False) -> None:
        self.B = int(B)
        self.cfg = cfg if isinstance(cfg, FeatureConfig) else FeatureConfig.from_dict(cfg)
        self.H = int(self.cfg.flag_history)
        self.diag_keys = [str(k) for k in self.cfg.base_diag]
        self.strict = bool(strict)
        self.bank = None
        self.env = None
        self._reset_state()

    # ------------------------------------------------------------------------------------------ layout
    @property
    def dim(self) -> int:
        d = 2 * self.H
        if self.cfg.transitions:
            d += 4
        d += len(self.diag_keys)
        if self.cfg.base_lead:
            d += 2
        return d

    def feature_names(self) -> list[str]:
        names = [f"ex_h{j}" for j in range(self.H)] + [f"ey_h{j}" for j in range(self.H)]
        if self.cfg.transitions:
            names += ["ex_trans_age", "ey_trans_age", "ex_run", "ey_run"]
        names += [f"diag_{k}" for k in self.diag_keys]
        if self.cfg.base_lead:
            names += ["base_lead_x", "base_lead_y"]
        return names

    # ------------------------------------------------------------------------------------------ state
    def _reset_state(self) -> None:
        B, H = self.B, max(self.H, 1)
        self.ex_hist = np.zeros((B, H), np.float32)
        self.ey_hist = np.zeros((B, H), np.float32)
        self.ex_prev = np.zeros(B, bool)
        self.ey_prev = np.zeros(B, bool)
        self.seen = np.zeros(B, bool)
        self.t_ex_trans = np.zeros(B, np.int64)
        self.t_ey_trans = np.zeros(B, np.int64)
        self.ex_run = np.zeros(B, np.int64)
        self.ey_run = np.zeros(B, np.int64)
        self.n_packets = np.zeros(B, np.int64)

    def attach(self, env) -> ExtraFeatures:
        """Hook the env instance: record every ingested packet and reset with the obs builder."""
        ob = env.obs_builder
        if getattr(ob, "_extra_features_hooked", False):
            raise RuntimeError("ExtraFeatures.attach: this env is already hooked")
        orig_on_packet, orig_reset = ob.on_packet, ob.reset
        feat = self

        def on_packet(t, gx, gy, f8, f9, ex, ey, mask=None):
            orig_on_packet(t, gx, gy, f8, f9, ex, ey, mask=mask)
            feat.on_packet(t, ex, ey, mask)

        def reset():
            orig_reset()
            feat._reset_state()

        ob.on_packet = on_packet
        ob.reset = reset
        ob._extra_features_hooked = True
        self.env = env
        self.bank = getattr(env, "bank", None)
        if self.strict and self.bank is None and (self.cfg.base_lead or self.diag_keys):
            raise ValueError("base_lead / base_diag features need an env with a controller bank")
        return self

    def on_packet(self, t, ex, ey, mask=None) -> None:
        e = np.arange(self.B) if mask is None else np.flatnonzero(np.asarray(mask, bool))
        if e.size == 0:
            return
        t = np.asarray(t, np.int64).reshape(-1)[e]
        ex = np.asarray(ex, bool).reshape(-1)[e]
        ey = np.asarray(ey, bool).reshape(-1)[e]
        if self.H > 0:
            self.ex_hist[e, 1:] = self.ex_hist[e, :-1]
            self.ey_hist[e, 1:] = self.ey_hist[e, :-1]
            self.ex_hist[e, 0] = ex
            self.ey_hist[e, 0] = ey
        first = ~self.seen[e]
        chx = (ex != self.ex_prev[e]) | first
        chy = (ey != self.ey_prev[e]) | first
        self.t_ex_trans[e[chx]] = t[chx]
        self.t_ey_trans[e[chy]] = t[chy]
        self.ex_run[e] = np.where(chx, 1, self.ex_run[e] + 1)
        self.ey_run[e] = np.where(chy, 1, self.ey_run[e] + 1)
        self.ex_prev[e], self.ey_prev[e] = ex, ey
        self.seen[e] = True
        self.n_packets[e] += 1

    # ------------------------------------------------------------------------------------------ output
    def __call__(self, st: EnvState) -> np.ndarray:
        parts: list[np.ndarray] = []
        if self.H > 0:
            parts += [self.ex_hist, self.ey_hist]
        if self.cfg.transitions:
            clip = float(self.cfg.age_clip)
            t_now = np.asarray(st.t_now, np.int64)
            ax = np.where(self.seen, (t_now - self.t_ex_trans) / US_PER_100MS, clip)
            ay = np.where(self.seen, (t_now - self.t_ey_trans) / US_PER_100MS, clip)
            hn = float(max(self.H, 1))
            parts.append(np.stack([np.clip(ax, 0.0, clip), np.clip(ay, 0.0, clip),
                                   np.minimum(self.ex_run, 10 * hn) / hn, np.minimum(self.ey_run, 10 * hn) / hn],
                                  axis=1))
        if self.diag_keys:
            if self.bank is not None:
                d = self.bank.diagnostics(self.diag_keys)
                for j, k in enumerate(self.diag_keys):
                    d[:, j] /= DIAG_SCALES.get(k, 1.0)
                    c = DIAG_CLIPS.get(k)
                    if c is not None:
                        d[:, j] = np.clip(d[:, j], -c, c)
            else:
                d = np.zeros((self.B, len(self.diag_keys)))
            parts.append(d)
        if self.cfg.base_lead:
            if self.bank is not None:
                base = self.bank.command(st.t_send).astype(np.float64)  # memoised per send instant
                target = st.green.astype(np.float64) + (st.sg.astype(np.float64) - BLUE_SIZE)[:, None]
                lead = (base - target) / np.maximum(st.v_ref, 1.0)[:, None]
            else:
                lead = np.zeros((self.B, 2))
            parts.append(lead)
        if not parts:
            return np.zeros((self.B, 0))
        return np.concatenate([np.asarray(p, np.float64).reshape(self.B, -1) for p in parts], axis=1)


def feature_names_for(cfg: FeatureConfig | dict | None) -> Sequence[str]:
    return ExtraFeatures(1, cfg).feature_names()
