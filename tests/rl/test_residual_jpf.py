"""Residual SAC on jpf (configs/sac_residual_jpf.yaml): the jpf / flag-blue feature blocks (dims, names, finite,
zeros on a lead base), the window-aware shaping switch (the lam term is zeroed only in-window), the per-reset cell /
profile randomiser, and a 2k-step training smoke run of the config (tiny nets) without NaNs."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from chase.classical.registry import make as make_controller
from chase.envs.chase_env import ChaseEnv
from chase.envs.controllers import residual_base_from_controllers
from chase.envs.reward import RewardAligner
from chase.rl.features import JPF_FEATURE_NAMES
from chase.rl.residual import ChaseTrainConfig, ChaseTrainer, EnvSpec, ResidualConfig, _systematic, build_env
from chase.rl.sac import SACConfig

REPO = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(REPO / "configs" / "sac_residual_jpf.yaml"))
B = 4
BASE_OBS = 56
RES_EXTRAS = 2 * 16 + 4 + 10 + 2     # sac_residual.yaml extras (48)
DELAY = 6
NEW = 4 * 8 + len(JPF_FEATURE_NAMES)  # flag/blue history (32) + jpf block (12)


def _spec(**kw) -> EnvSpec:
    e = copy.deepcopy(CFG["env"])
    e["n_envs"] = B
    e.update(kw)
    return EnvSpec.from_dict(e)


def _roll(env, n: int, seed: int, a: float = 0.0):
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(n):
        obs, *_ = env.step(rng.uniform(-a, a, (env.B, 2)).astype(np.float32) if a else np.zeros((env.B, 2), np.float32))
    return obs


# ================================================================================================ features
def test_feature_blocks_dims_names_finite() -> None:
    env = build_env(_spec(profile_mix=None, cells=[[200, 50]], cell_weights=None), B, "nominal")
    assert env.features.dim == RES_EXTRAS + NEW + DELAY
    assert env.obs_dim == BASE_OBS + RES_EXTRAS + NEW + DELAY
    names = env.features.feature_names()
    assert len(names) == env.features.dim
    assert names[RES_EXTRAS:RES_EXTRAS + 4] == ["fb0_ex", "fb0_ey", "fb0_blue_dx", "fb0_blue_dy"]
    assert names[RES_EXTRAS + 32:RES_EXTRAS + NEW] == list(JPF_FEATURE_NAMES)
    seen_window = False
    obs, _ = env.reset(seed=11)
    for _ in range(1500):  # ~2.5 paths at (200, 50): at least one jpf window per env
        obs, *_ = env.step(np.zeros((B, 2), np.float32))
        assert np.isfinite(obs).all()
        x = env.features.base(env.state)
        jb = x[:, RES_EXTRAS + 32:RES_EXTRAS + NEW]
        assert np.all(np.abs(jb) <= 10.0)
        if (jb[:, 0] > 0.5).any():
            seen_window = True
            w = jb[:, 0] > 0.5
            assert np.all(jb[w, 2] == 1.0)           # the clock predicts inside a window
            assert np.all((jb[w, 7] >= -1e-6) & (jb[w, 7] <= 1 + 1e-6))  # P(in)
    assert seen_window
    fb = x[:, RES_EXTRAS:RES_EXTRAS + 32].reshape(B, 8, 4)
    assert set(np.unique(fb[:, :, :2])) <= {0.0, 1.0}
    assert np.all(np.abs(fb[:, :, 2:]) <= 5.0)
    f = env.features.base
    assert f.n_blue_packets > 0 and f.n_blue_matched / f.n_blue_packets > 0.9  # echo identifies the scored blue


def test_lead_base_same_layout_zero_jpf_block() -> None:
    env = build_env(_spec(base="lead", profile_mix=None, cells=[[200, 50]], cell_weights=None), B, "nominal")
    assert env.obs_dim == BASE_OBS + RES_EXTRAS + NEW + DELAY
    _roll(env, 200, seed=3)
    x = env.features.base(env.state)
    assert np.all(x[:, RES_EXTRAS + 32:RES_EXTRAS + NEW] == 0.0)
    assert np.isfinite(x).all()


# ================================================================================================ shaping switch
def _ticks(env_idx, flag, dx, dy, seq):
    n = len(env_idx)
    c = np.zeros(n, dtype=[("env", np.int64), ("seq", np.int64), ("flag", np.int64), ("dx", np.float64),
                           ("dy", np.float64)])
    c["env"], c["seq"], c["flag"], c["dx"], c["dy"] = env_idx, seq, flag, dx, dy
    return c


def test_aligner_lam_scale_zeroes_only_the_shaping_term() -> None:
    lam, two_t = 0.1, np.array([10.0, 10.0])
    al = RewardAligner(2, lam, two_t)
    al.register(np.array([0, 0]), np.array([0, 0]), np.array([0, 0]))
    al.register(np.array([1, 1]), np.array([1, 1]), np.array([0, 0]))
    al.lam_scale = np.array([0.0, 1.0])  # env 0 in the window, env 1 not
    # one tick per env per chunk (as the twin emits them): flagged + off-centre, then clean + off-centre
    al.update([_ticks([0, 1], [1, 1], [5, 5], [0, 0], [0, 0]), _ticks([0, 1], [0, 0], [5, 5], [0, 0], [0, 0])], [])
    out = al.update([_ticks([0, 1], [0, 0], [0, 0], [0, 0], [1, 1])], [])  # seq 1 closes seq 0
    r = {b: rew for b, _step, rew, _n in out}
    assert r[0] == pytest.approx(-0.5)                          # mean(-1, 0): flag term only
    assert r[1] == pytest.approx(-0.5 - lam * 0.25)             # + lam * (5/10)^2 on both ticks
    # default (no switch): unchanged behaviour
    assert np.all(RewardAligner(2, lam, two_t).lam_scale == 1.0)


class _WindowLead:
    """lead that reports jpf_in_window per a fixed pattern of its command count."""

    name = "lead_win"

    def __init__(self, pattern):
        self.inner = make_controller("lead", profile="nominal", tuned=True)
        self.pattern = pattern
        self.k = 0

    def reset(self, cfg):
        self.inner.reset(cfg)
        self.k = 0

    def observe(self, *a):
        self.inner.observe(*a)

    def command(self, t):
        self.k += 1
        return self.inner.command(t)

    def diagnostics(self):
        d = dict(self.inner.diagnostics())
        d["jpf_in_window"] = float(self.pattern(self.k))
        return d

    @property
    def delay(self):
        return self.inner.delay


def _window_env(pattern, shaping: bool, reward_mode="aligned") -> ChaseEnv:
    base_fn = residual_base_from_controllers(lambda: _WindowLead(pattern), B)
    return ChaseEnv(n_envs=B, profile="nominal", speed=200, size=50, action_mode="residual", reward_mode=reward_mode,
                    command_clock_ms=5.5, base_fn=base_fn, shaping_in_window=shaping)


def _aligned(env, n, seed):
    env.reset(seed=seed)
    rew, scales = {}, []
    for _ in range(n):
        _o, r, _te, _tr, info = env.step(np.zeros((B, 2), np.float32))
        scales.append(env.aligner.lam_scale.copy())
        for b, step, rr, _n in info["aligned"]:
            rew[(b, step)] = rr
    return rew, np.array(scales)


def test_env_shaping_switch_in_window_only() -> None:
    on, s_on = _aligned(_window_env(lambda k: 1, True), 400, 5)
    assert np.all(s_on == 1.0)                                     # default: the switch does nothing
    off_never, s_never = _aligned(_window_env(lambda k: 0, False), 400, 5)
    assert np.all(s_never == 1.0) and off_never == on              # never in the window: identical rewards
    off_all, s_all = _aligned(_window_env(lambda k: 1, False), 400, 5)
    assert np.all(s_all == 0.0)
    keys = sorted(set(on) & set(off_all))
    a, b = np.array([on[k] for k in keys]), np.array([off_all[k] for k in keys])
    assert np.all(b >= a - 1e-12) and np.any(b > a)                # only the (<= 0) lam term was removed
    assert np.all((b <= 0) & (b >= -1))                            # = -(flagged fraction of the ticks)
    _alt, s_alt = _aligned(_window_env(lambda k: k % 2, False), 200, 5)
    assert set(np.unique(s_alt)) == {0.0, 1.0}                     # per step, from the base's report


def test_proxy_reward_switch() -> None:
    env_on, env_off = _window_env(lambda k: 1, True, "proxy"), _window_env(lambda k: 1, False, "proxy")
    env_on.reset(seed=2)
    env_off.reset(seed=2)
    for _ in range(100):
        _o, r_on, *_ = env_on.step(np.zeros((B, 2), np.float32))
        _o, r_off, *_ = env_off.step(np.zeros((B, 2), np.float32))
        st = env_off.state
        assert np.allclose(r_off, -(st.ex | st.ey).astype(np.float32))
        assert np.all(r_off >= r_on - 1e-6)


# ================================================================================================ randomiser
def test_systematic_sampling_counts() -> None:
    rng = np.random.default_rng(0)
    k = _systematic(rng, [0.4, 0.3, 0.3], 10)
    c = np.bincount(k, minlength=3)
    assert c.sum() == 10 and np.all(np.abs(c - np.array([4, 3, 3])) <= 1)


def test_randomiser_pairs_profiles_and_curriculum() -> None:
    spec = _spec()
    env = build_env(spec, 10, "nominal", mix_start=1000)
    rnd = env.randomiser
    env.reset(seed=1)
    assert set(rnd.profile_of.tolist()) == {"nominal"}               # before mix_start: the env's profile
    cells = {tuple(c) for c in spec.cells}
    assert all((int(s), float(z)) in {(a, float(b)) for a, b in cells} for s, z in zip(env.speed, env.size))
    rnd.set_step(1000)
    env.reset(seed=2)
    prof = rnd.profile_of.tolist()
    assert prof.count("nominal") in (5, 6, 7) and prof.count("harsh") in (2, 3, 4)
    tw = env.backend.twin
    harsh = np.array([p == "harsh" for p in prof])
    nom = np.array([p == "nominal" for p in prof])
    assert tw.profile == env.backend.profile                          # restored after the per-profile re-reset
    # harsh envs got harsh timing (stall_prob 0.005), nominal ones nominal timing (0.001)
    assert np.allclose(tw.tp["stall_prob"][harsh], 0.005) and np.allclose(tw.tp["stall_prob"][nom], 0.001)
    ev = build_env(spec, 8, "nominal")                                # eval env: always mixed, same seed = same draw
    ev.reset(seed=100000)
    p1, c1 = ev.randomiser.profile_of.tolist(), ev.speed.copy()
    ev.reset(seed=100000)
    assert ev.randomiser.profile_of.tolist() == p1 and np.array_equal(ev.speed, c1)


# ================================================================================================ training smoke
def test_training_smoke_2k_steps_no_nans(tmp_path) -> None:
    cfg = copy.deepcopy(CFG)
    spec = EnvSpec.from_dict({**cfg["env"], "n_envs": B, "reset_every_steps": 800})
    sc = SACConfig.from_dict({**cfg["sac"], "hidden": [32, 32]})
    tc = ChaseTrainConfig.from_dict({**cfg["train"], "n_envs": B, "total_steps": 2000, "warmup_steps": 400,
                                     "batch_size": 64, "buffer_size": 10000, "eval_every": 1000, "eval_envs": 2,
                                     "eval_paths": 2, "eval_max_steps": 1500, "checkpoint_every": 10**9,
                                     "log_every": 200, "tensorboard": False, "log_dir": str(tmp_path),
                                     "threads": 1})
    assert tc.n_step == 3 and spec.reward_mode == "aligned" and not spec.shaping_in_window
    tr = ChaseTrainer(spec, sc, tc, ResidualConfig.from_dict(cfg["residual"]))
    assert tr.mix_start == 300
    res = tr.train()
    tr.close()
    assert res["steps"] >= 2000 and tr.agent.n_updates > 0
    buf = tr.buffer.buffer
    n = len(buf)
    assert n > 500
    for k in ("obs", "next_obs", "rew", "disc", "act"):
        assert np.isfinite(getattr(buf, k)[:n]).all(), k
    assert np.allclose(buf.disc[:n], 0.9 ** 3)                       # full 3-step windows only (never flushed)
    assert np.all(buf.rew[:n] <= 0)
    for p in tr.agent.actor.parameters():
        assert torch.isfinite(p).all()
    assert all(np.isfinite(ev["eval_mean"]) for ev in res["eval_history"])
    assert set(tr.env.randomiser.profile_of.tolist()) - {"nominal"}  # mixed after 15 % of the steps
