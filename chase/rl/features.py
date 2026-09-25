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
* **flag / scored-blue history** (``flag_blue: n``, off by default; active sensing study §3 (c)): the last ``n``
  packets' ``(ex, ey)`` each with the blue that packet scored, relative to the base's current target,
  ``(blue - base_cmd) / 2T`` (clipped).  The scored blue is identified client-side from the echo: the newest of the
  obs builder's last ``M`` sent commands with ``|green - cmd| == |diff|`` on both axes (else the previous one).
* **jpf block** (``jpf_diag: true``, off by default): the base's ``jpf_*`` diagnostics (``JPF_KEYS`` order, NaN-safe
  with a validity bit; ticks / 100, px / 2T, probabilities as is, counts / 10 or / 50).  Bases without them (lead)
  give zeros, so a lead control run has the same obs layout.
* **lead delta** (``lead_delta: true``, off by default; blend-gate SAC, :mod:`chase.rl.blend`): the base's command
  minus the command its internal lead would have sent at the same instant, ``(c_jpf - c_lead) / 2T`` (clipped at
  ``flag_blue_clip``): 0 outside jpf's window and on bases without ``lead_cmd``.  Needs ``expose_lead`` on the jpf
  controllers (``install_blend`` sets it); zeros otherwise.
* **stall block** (``stall_diag: true``, off by default; ``chase/classical/stall.py``): the base's UI-stall
  diagnostics (``STALL_FEATURE_NAMES``): stall visibly in progress (0/1), its elapsed time / 100 ms, the stall time
  measured in the current path / 100 ms, the ticks lost / 10 and a validity bit.  Only stall-aware bases
  (``lead_sa`` / ``jpf_sa``) report them; other bases give zeros (validity 0), so the layout is fixed.
* ``command_first: true`` asks the base for its command (memoised per send instant) *before* any diagnostics are
  read, so every diagnostic describes the command about to be sent (and the per-step diagnostics cache,
  :func:`install_diag_cache`, is hit once instead of twice).

New blocks are appended after the existing ones: configs without them keep their exact obs layout.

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

__all__ = ["DEFAULT_DIAG_KEYS", "DIAG_SCALES", "JPF_FEATURE_NAMES", "STALL_FEATURE_NAMES", "ExtraFeatures",
           "FeatureConfig", "install_diag_cache", "raw_diagnostics"]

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


# jpf block (fixed order).  Values are divided by the scale noted, NaN -> 0 (+ the validity bit where NaN is
# informative), then clipped at +-JPF_CLIP.
JPF_FEATURE_NAMES: tuple[str, ...] = (
    "jpf_in_window",        # 0/1
    "jpf_ticks_to_end",     # predicted UI ticks to the old path's last tick (negative inside the window) / 100
    "jpf_ttl_valid",        # 1 = the junction clock gives a prediction (ticks_to_end is not NaN)
    "jpf_p0_rel_x",         # p0 estimate - newest green, / 2T
    "jpf_p0_rel_y",
    "jpf_target_rel_x",     # posterior (greedy) target - p0, / 2T (0 outside the window)
    "jpf_target_rel_y",
    "jpf_p_in",             # P(inside) of the chosen target (0 outside the window)
    "jpf_sd",               # posterior sd / 2T (0 outside the window)
    "jpf_n_snap",           # snapshots since the window opened / 10
    "jpf_n_flag",           # flags conditioned on since the window opened / 50
    "jpf_sigma_t",          # junction clock sd in ticks / 10
)
JPF_CLIP = 10.0

# stall block (fixed order; a separate block appended after every existing one, so JPF_FEATURE_NAMES and every
# existing checkpoint's obs layout are unchanged).  Keys come from chase.classical.stall.STALL_DIAG_KEYS.
STALL_FEATURE_NAMES: tuple[str, ...] = (
    "stall_active",          # 0/1: the snapshot is frozen although the green should move (stall in progress)
    "stall_elapsed",         # ms since the last distinct snapshot while active / 100 (0 otherwise)
    "stalls_in_path",        # stall time measured since the current path's start (junction anchor) / 100 ms
    "ticks_lost",            # the same in estimated UI ticks / 10
    "stall_valid",           # 1 = the base reports stall diagnostics (lead_sa / jpf_sa)
)
STALL_CLIP = 10.0


def raw_diagnostics(bank) -> list[dict]:
    """Per controller ``diagnostics()`` dicts, NaN kept (``ControllerBank.diagnostics`` maps NaN -> 0), memoised
    when :func:`install_diag_cache` hooked the bank."""
    cache = getattr(bank, "_diag_cache_fn", None)
    if cache is not None:
        return cache()
    return [c.diagnostics() or {} for c in bank.controllers]


def install_diag_cache(bank) -> None:
    """Memoise ``bank.diagnostics`` per information state (instance hook, ``chase/envs`` untouched).

    Every feature block (base_diag, delay, jpf) and the env's window-aware shaping read the same diagnostics once
    per step; the cache key is (reset generation, ``n_observe``, ``n_command``), which change on every packet /
    command, so a cached value is exactly what a fresh call would return.  jpf's ``diagnostics()`` also takes the
    median of its ever-growing per-command timing lists (``cmd_ms`` / ``win_cmd_ms``; ~0.3 ms per env at 10k
    commands); those two monitoring keys are not features, so the lists are swapped out for the call (the keys read
    NaN through this cache; the lists themselves are untouched)."""
    if getattr(bank, "_diag_cache_fn", None) is not None:
        return
    from chase.envs.controllers import _num

    state = {"gen": 0, "key": None, "dicts": None}
    orig_reset = bank.reset

    def reset(speed, size):
        orig_reset(speed, size)
        state["gen"] += 1
        state["key"] = None

    def dicts() -> list[dict]:
        key = (state["gen"], bank.n_observe, bank.n_command)
        if state["key"] != key:
            out = []
            for c in bank.controllers:
                lists = (getattr(c, "cmd_ms", None), getattr(c, "win_cmd_ms", None))
                swap = isinstance(lists[0], list) and isinstance(lists[1], list)
                if swap:
                    c.cmd_ms, c.win_cmd_ms = [], []
                try:
                    out.append(c.diagnostics() or {})
                finally:
                    if swap:
                        c.cmd_ms, c.win_cmd_ms = lists
            state["key"], state["dicts"] = key, out
        return state["dicts"]

    def diagnostics(keys):
        out = np.zeros((bank.B, len(keys)), np.float64)
        for b, d in enumerate(dicts()):
            for j, k in enumerate(keys):
                if k in d:
                    out[b, j] = _num(d[k])
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    bank.reset = reset
    bank.diagnostics = diagnostics
    bank._diag_cache_fn = dicts


@dataclass
class FeatureConfig:
    flag_history: int = 16            # packets of ex/ey history (0 disables)
    transitions: bool = True          # ages of the last ex/ey transitions + current run lengths
    age_clip: float = 20.0            # transition ages clipped at this many 100 ms units (2 s)
    base_diag: list[str] = field(default_factory=lambda: list(DEFAULT_DIAG_KEYS))  # [] disables
    base_lead: bool = True            # (base - green - (Sg - 20)) / v_ref (needs a controller bank)
    flag_blue: int = 0                # last n packets' (ex, ey, scored blue - base target) (0 disables)
    flag_blue_clip: float = 5.0       # blue offsets clipped at this many 2T
    jpf_diag: bool = False            # the base's jpf_* diagnostics block (JPF_FEATURE_NAMES)
    command_first: bool = False       # query the base's command before reading any diagnostics
    lead_delta: bool = False          # (base command - its internal lead's command) / 2T (blend-gate SAC)
    stall_diag: bool = False          # the base's UI-stall diagnostics block (STALL_FEATURE_NAMES; lead_sa / jpf_sa)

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
        self.HB = int(self.cfg.flag_blue)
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
        d += 4 * self.HB
        if self.cfg.jpf_diag:
            d += len(JPF_FEATURE_NAMES)
        if self.cfg.lead_delta:
            d += 2
        if self.cfg.stall_diag:
            d += len(STALL_FEATURE_NAMES)
        return d

    def feature_names(self) -> list[str]:
        names = [f"ex_h{j}" for j in range(self.H)] + [f"ey_h{j}" for j in range(self.H)]
        if self.cfg.transitions:
            names += ["ex_trans_age", "ey_trans_age", "ex_run", "ey_run"]
        names += [f"diag_{k}" for k in self.diag_keys]
        if self.cfg.base_lead:
            names += ["base_lead_x", "base_lead_y"]
        for j in range(self.HB):
            names += [f"fb{j}_ex", f"fb{j}_ey", f"fb{j}_blue_dx", f"fb{j}_blue_dy"]
        if self.cfg.jpf_diag:
            names += list(JPF_FEATURE_NAMES)
        if self.cfg.lead_delta:
            names += ["lead_delta_x", "lead_delta_y"]
        if self.cfg.stall_diag:
            names += list(STALL_FEATURE_NAMES)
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
        HB = max(self.HB, 1)
        self.fb_flags = np.zeros((B, HB, 2), np.float64)   # (ex, ey) newest first
        self.fb_blue = np.zeros((B, HB, 2), np.float64)    # scored blue (top-left) of that packet
        self.fb_n = np.zeros(B, np.int64)                  # packets recorded (slots >= fb_n are empty)
        self.last_blue = np.zeros((B, 2), np.float64)
        self.has_blue = np.zeros(B, bool)
        self.n_blue_matched = 0
        self.n_blue_packets = 0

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
            if feat.HB > 0:
                feat.on_packet_blue(ob, gx, gy, ex, ey, mask)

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

    def on_packet_blue(self, ob, gx, gy, ex, ey, mask=None) -> None:
        """Record (ex, ey, scored blue) for the packet just ingested by the obs builder ``ob`` (its ``diff`` is
        this packet's |green - blue| and ``cmd_xy`` the last M commands sent, newest first)."""
        e = np.arange(self.B) if mask is None else np.flatnonzero(np.asarray(mask, bool))
        if e.size == 0:
            return
        g = np.stack([np.asarray(gx).reshape(-1)[e], np.asarray(gy).reshape(-1)[e]], axis=1).astype(np.int64)
        diff = ob.diff[e].astype(np.int64)
        cmd = ob.cmd_xy[e].astype(np.int64)                                   # (n, M, 2)
        live = np.arange(cmd.shape[1])[None, :] < ob.n_cmd[e][:, None]
        eq = (np.abs(g[:, None, :] - cmd) == diff[:, None, :]).all(axis=2) & live
        hit = eq.any(axis=1)
        j = np.argmax(eq, axis=1)                                             # newest matching command
        blue = np.where(hit[:, None], cmd[np.arange(e.size), j], self.last_blue[e])
        # nothing identified yet: fall back to the newest command, else the green itself (offset ~ -(Sg - 20))
        none = ~hit & ~self.has_blue[e]
        if none.any():
            has_cmd = ob.n_cmd[e] > 0
            blue[none] = np.where(has_cmd[none, None], cmd[none, 0], g[none])
        self.last_blue[e] = blue
        self.has_blue[e] |= hit
        self.n_blue_matched += int(hit.sum())
        self.n_blue_packets += int(e.size)
        self.fb_flags[e, 1:] = self.fb_flags[e, :-1]
        self.fb_blue[e, 1:] = self.fb_blue[e, :-1]
        self.fb_flags[e, 0, 0] = np.asarray(ex, bool).reshape(-1)[e]
        self.fb_flags[e, 0, 1] = np.asarray(ey, bool).reshape(-1)[e]
        self.fb_blue[e, 0] = blue
        self.fb_n[e] += 1

    def _base_cmd(self, st: EnvState) -> np.ndarray:
        if self.bank is not None:
            return self.bank.command(st.t_send).astype(np.float64)  # memoised per send instant
        return st.green.astype(np.float64) + (st.sg.astype(np.float64) - BLUE_SIZE)[:, None]

    def _flag_blue_block(self, st: EnvState) -> np.ndarray:
        HB = self.HB
        two_t = np.maximum(np.asarray(st.two_t, np.float64), 1e-6)
        rel = (self.fb_blue[:, :HB] - self._base_cmd(st)[:, None, :]) / two_t[:, None, None]
        c = float(self.cfg.flag_blue_clip)
        out = np.concatenate([self.fb_flags[:, :HB], np.clip(rel, -c, c)], axis=2)  # (B, HB, 4)
        empty = np.arange(HB)[None, :] >= self.fb_n[:, None]
        out[empty] = 0.0
        return out.reshape(self.B, 4 * HB)

    def _jpf_block(self, st: EnvState) -> np.ndarray:
        out = np.zeros((self.B, len(JPF_FEATURE_NAMES)))
        if self.bank is None:
            return out
        two_t = np.maximum(np.asarray(st.two_t, np.float64), 1e-6)
        for b, d in enumerate(raw_diagnostics(self.bank)):
            if "jpf_in_window" not in d:
                continue

            def g(k, default=0.0):
                v = d.get(k, default)
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    return default
                return v if np.isfinite(v) else default

            ttl = d.get("jpf_ticks_to_end", float("nan"))
            ttl_ok = ttl is not None and np.isfinite(float(ttl))
            T = g("jpf_tick_ms_hat", 5.5) or 5.5
            out[b] = (g("jpf_in_window"), g("jpf_ticks_to_end") / 100.0, float(ttl_ok),
                      g("jpf_p0_rel_x") / two_t[b], g("jpf_p0_rel_y") / two_t[b],
                      g("jpf_target_rel_x") / two_t[b], g("jpf_target_rel_y") / two_t[b],
                      g("jpf_p_in"), g("jpf_sd") / two_t[b], g("jpf_n_snap") / 10.0, g("jpf_n_flag") / 50.0,
                      g("jpf_sigma_t_ms") / T / 10.0)
        return np.clip(out, -JPF_CLIP, JPF_CLIP)

    def _stall_block(self, st: EnvState) -> np.ndarray:
        out = np.zeros((self.B, len(STALL_FEATURE_NAMES)))
        if self.bank is None:
            return out
        for b, d in enumerate(raw_diagnostics(self.bank)):
            if "stall_active" not in d:
                continue
            vals = []
            for k in ("stall_active", "stall_elapsed_ms", "stalls_in_current_path_ms", "ticks_lost_estimate"):
                try:
                    v = float(d.get(k, 0.0))
                except (TypeError, ValueError):
                    v = 0.0
                vals.append(v if np.isfinite(v) else 0.0)
            out[b] = (vals[0], vals[1] / 100.0, vals[2] / 100.0, vals[3] / 10.0, 1.0)
        return np.clip(out, -STALL_CLIP, STALL_CLIP)

    def _lead_delta_block(self, st: EnvState) -> np.ndarray:
        if self.bank is None:
            return np.zeros((self.B, 2))
        from chase.rl.blend import lead_commands

        base = self._base_cmd(st)
        two_t = np.maximum(np.asarray(st.two_t, np.float64), 1e-6)
        c = float(self.cfg.flag_blue_clip)
        return np.clip((base - lead_commands(self.bank, base)) / two_t[:, None], -c, c)

    # ------------------------------------------------------------------------------------------ output
    def __call__(self, st: EnvState) -> np.ndarray:
        parts: list[np.ndarray] = []
        if self.cfg.command_first and self.bank is not None:
            self.bank.command(st.t_send)  # memoised: the env's base_scale() reuses it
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
        if self.HB > 0:
            parts.append(self._flag_blue_block(st))
        if self.cfg.jpf_diag:
            parts.append(self._jpf_block(st))
        if self.cfg.lead_delta:
            parts.append(self._lead_delta_block(st))
        if self.cfg.stall_diag:
            parts.append(self._stall_block(st))
        if not parts:
            return np.zeros((self.B, 0))
        return np.concatenate([np.asarray(p, np.float64).reshape(self.B, -1) for p in parts], axis=1)


def feature_names_for(cfg: FeatureConfig | dict | None) -> Sequence[str]:
    return ExtraFeatures(1, cfg).feature_names()
