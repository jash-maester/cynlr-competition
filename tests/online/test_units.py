"""StateBuilder, reward, CommandTracker (verified tagging), n-step assembly, shards, replay, schedule, numpy actor."""
from __future__ import annotations

import numpy as np
import pytest

from chase.online.reward import StepReward, green_size, packet_reward, size_offset, tolerance_T
from chase.online.schedule import scheduled_mode
from chase.online.state import StateBuilder
from chase.online.transitions import NStepAssembler, ShardWriter, Step, load_shard
from chase.online.verify import CommandTracker, ResponsivenessMonitor
from chase.protocol import Observation


# ------------------------------------------------------------------------------------------------ state
def test_state_dims_and_finiteness():
    sb = StateBuilder()
    assert sb.obs_dim == 60
    assert StateBuilder(box_features=False).obs_dim == 56
    assert not sb.ready and np.all(sb.build(0) == 0)
    rng = np.random.default_rng(0)
    t = 0
    g = np.array([600.0, 300.0])
    for k in range(500):
        t += int(rng.integers(3000, 20000))
        if k % 5 == 0:
            g += rng.normal(size=2) * 15
        o = Observation(int(g[0]), int(g[1]), int(rng.integers(0, 2000)), int(rng.integers(0, 2000)),
                        bool(rng.random() < 0.3), bool(rng.random() < 0.3))
        sb.on_packet(t, o)
        if k % 2 == 0:
            sb.on_command(t, int(g[0] + rng.normal() * 100), int(g[1] + rng.normal() * 100))
        s = sb.build(t + 1000, applied_frac=float(rng.random()), box=(28, 593, 28, 686))
        assert s.shape == (60,) and s.dtype == np.float32 and np.all(np.isfinite(s))
    # extreme / degenerate inputs stay finite and clipped
    sb.on_packet(t + 1, Observation(10**6, -(10**6), 2**31 - 1, 0, True, False))
    s = sb.build(t + 2, applied_frac=float("nan"), box=(28, 593, 28, 686))
    assert np.all(np.isfinite(s)) and np.abs(s).max() <= 50.0


def test_state_layout():
    sb = StateBuilder(size=50, speed=200)
    sb.on_packet(0, Observation(500, 300, 10, 20, False, True))
    sb.on_packet(8_000, Observation(500, 300, 10, 20, True, False))
    sb.on_packet(40_000, Observation(540, 280, 30, 40, False, False))  # new snapshot 40 ms later
    sb.on_command(41_000, 600, 250)
    s = sb.build(50_000, applied_frac=0.75, box=(28, 593, 28, 686))
    assert s[0] == 0 and s[1] == 0 and s[2] == pytest.approx(0.1)            # newest snapshot, age 10 ms
    assert s[3] == pytest.approx(-40 / 50) and s[4] == pytest.approx(20 / 50)  # previous snapshot, relative
    assert s[18] == pytest.approx(10.0) and s[19] == pytest.approx(-5.0)       # 1 px/ms * 10, -0.5 px/ms * 10
    assert s[20] == pytest.approx(0.1)
    assert (s[21], s[22]) == (0.0, 0.0) and (s[23], s[24]) == (1.0, 0.0) and (s[25], s[26]) == (0.0, 1.0)
    assert s[39] == pytest.approx(30 / 50) and s[40] == pytest.approx(40 / 50)
    assert s[41] == pytest.approx(60 / 50) and s[42] == pytest.approx(-30 / 50) and s[43] == pytest.approx(0.09)
    assert s[44:47].tolist() == [0.0, 0.0, 10.0]                              # missing command slot
    assert s[53] == pytest.approx(0.75)
    assert s[54] == pytest.approx(0.5) and s[55] == pytest.approx(0.4)
    assert s[56] == pytest.approx((593 - 540) / 50) and s[59] == pytest.approx((280 - 28) / 50)


# ------------------------------------------------------------------------------------------------ reward
def test_reward_values():
    assert green_size(50) == 28 and size_offset(50) == 8
    assert 2 * tolerance_T(200, 50) == pytest.approx(37.6)
    two_T = 37.6
    assert packet_reward(False, False, 0, 0, two_T) == 0.0
    assert packet_reward(True, False, 0, 0, two_T) == pytest.approx(-0.5)
    assert packet_reward(True, True, 37.6, 37.6, two_T) == pytest.approx(-1.0 - 0.1 * 1.0)
    assert packet_reward(True, True, 1e6, 1e6, two_T) == pytest.approx(-1.0 - 0.1 * 3.0)  # capped
    sr = StepReward(two_T)
    sr.add(False, False, 0, 0)
    sr.add(True, True, 37.6, 37.6)
    assert sr.take() == pytest.approx((0.0 - 1.1) / 2)
    assert sr.take() == pytest.approx(-1.1)  # no packet in the step: repeat the last packet's reward


# ------------------------------------------------------------------------------------------------ verify
def test_verified_tagging():
    tr = CommandTracker(150.0, 2000.0)
    c1 = tr.register(0, 500, 300)
    tr.on_packet(40_000, 520, 310, 20, 10)       # shows c1 applied (both axes) 40 ms after sending
    c2 = tr.register(8_000, 510, 305)             # never shown
    tr.on_packet(60_000, 520, 310, 20, 10)
    assert tr.expire(100_000) == []               # nothing is decided before the window closes
    out = {o.id: o for o in tr.expire(200_000)}
    assert out[c1.id].applied and out[c1.id].verified and out[c1.id].delay_us == 40_000
    assert not out[c2.id].applied and not out[c2.id].verified and out[c2.id].axis_failed == (True, True)


def test_late_application_is_not_verified():
    """An identical command sent 300 ms earlier makes a match ambiguous (not fresh) -> not verified."""
    tr = CommandTracker(150.0, 2000.0)
    tr.register(0, 500, 300)
    c = tr.register(300_000, 500, 300)
    tr.on_packet(310_000, 520, 310, 20, 10)       # the blue at (500, 300): the old one or the new one?
    out = {o.id: o for o in tr.expire(1_000_000)}
    assert out[c.id].applied and not out[c.id].verified
    # a match after the window does not count either
    c3 = tr.register(2_000_000, 700, 400)
    tr.on_packet(2_200_000, 720, 410, 20, 10)
    o3 = {o.id: o for o in tr.expire(3_000_000)}[c3.id]
    assert not o3.applied and not o3.verified


def test_monitor():
    m = ResponsivenessMonitor(window_s=2.0, low_frac=0.2, min_n=50)
    for i in range(100):
        m.observe(i * 0.008, True)
    assert not m.unresponsive(0.8)
    for i in range(300):
        m.observe(1.0 + i * 0.008, False)
    assert m.unresponsive(3.4) and m.frac(3.4) < 0.2


# ------------------------------------------------------------------------------------------------ n-step
def _step(i: int, rew: float, mode=0) -> Step:
    return Step(np.full(3, i, np.float32), np.zeros(2, np.float32), rew, np.full(3, i + 1, np.float32), i, i, mode,
                False)


def test_nstep_returns_and_verdicts():
    asm = NStepAssembler(n=3, gamma=0.5)
    for i in range(5):
        asm.push(_step(i, float(i + 1)))
    assert asm.pop_ready(10) == []                  # verdicts missing
    for i in range(5):
        asm.set_verdict(i, verified=(i % 2 == 0), applied=True)
    out = asm.pop_ready(10)
    assert len(out) == 3                            # steps 0..2 have 3 successors in the open segment
    assert out[0]["rew"] == pytest.approx(1 + 0.5 * 2 + 0.25 * 3)
    assert out[0]["next_obs"][0] == 3 and out[0]["disc"] == pytest.approx(0.125)
    assert [t["verified"] for t in out] == [True, False, True]
    asm.break_segment()                             # e.g. HOLD: the tail is flushed with truncated horizons
    out = asm.pop_ready(10)
    assert len(out) == 2
    assert out[0]["rew"] == pytest.approx(4 + 0.5 * 5) and out[0]["disc"] == pytest.approx(0.25)
    assert out[1]["rew"] == pytest.approx(5) and out[1]["next_obs"][0] == 5


def test_nstep_verdict_before_push_and_timeout():
    asm = NStepAssembler(n=2, gamma=0.9, verdict_timeout_us=100)
    asm.set_verdict(0, True, True)
    asm.push(_step(0, -1.0))
    asm.push(_step(1, -1.0))
    asm.push(_step(2, -1.0))
    out = asm.pop_ready(1000)                       # step 1 never gets a verdict: times out as unverified
    assert [t["verified"] for t in out] == [True, False]


def test_shard_roundtrip(tmp_path):
    w = ShardWriter(tmp_path, prefix="t")
    w.add([{"obs": np.ones(60, np.float32), "act": np.zeros(2, np.float32), "rew": -0.5,
            "next_obs": np.ones(60, np.float32), "disc": 0.59, "verified": True, "applied": True, "mode": 1,
            "t_us": 5, "unreachable": True}] * 7)
    p = w.flush()
    assert p is not None and p.exists() and w.flush() is None
    assert not list(tmp_path.glob("*.tmp"))
    d = load_shard(p)
    assert d["obs"].shape == (7, 60) and d["verified"].all() and d["unreachable"].all() and d["mode"][0] == 1


def test_replay_verified_sampling():
    from chase.online.learner import OnlineReplay

    r = OnlineReplay(100, 4, 2, seed=0)
    ver = np.zeros(150, bool)
    ver[::10] = True
    d = {"obs": np.arange(150, dtype=np.float32)[:, None].repeat(4, 1), "next_obs": np.zeros((150, 4), np.float32),
         "act": np.zeros((150, 2), np.float32), "rew": np.zeros(150, np.float32), "disc": np.ones(150, np.float32),
         "verified": ver}
    r.add({k: v[:80] for k, v in d.items()})
    r.add({k: v[80:] for k, v in d.items()})        # wraps: rows 50..149 are kept
    assert len(r) == 100 and r.n_verified == int(ver[50:].sum())
    idx = r.sample_idx(64, verified_only=True)
    assert r.verified[idx].all()


# ------------------------------------------------------------------------------------------------ schedule
def test_schedule():
    kw = {"eval_every_min": 20, "eval_len_min": 2, "echo_every_min": 60, "echo_len_min": 1, "echo_at_start": True}
    m = lambda minute: scheduled_mode(minute * 60, **kw)
    assert m(0.5) == "echo" and m(1.5) == "train"
    assert m(20.5) == "eval" and m(21.9) == "eval" and m(22.1) == "train"
    assert m(60.5) == "echo" and m(61.5) == "eval" and m(62.9) == "eval" and m(63.1) == "train"
    assert m(80.1) == "eval" and m(120.2) == "echo"
    assert scheduled_mode(30, echo_at_start=False) == "train"


# ------------------------------------------------------------------------------------------------ policy
def test_numpy_actor_matches_torch(tmp_path):
    import torch

    from chase.online.policy import NumpyActor, load_weights, make_agent, publish_weights
    from chase.rl.normalizer import RunningNormalizer

    cfg = {"hidden": [64, 64], "actor_last_layer_zero_init": True, "init_log_std": -1.0}
    agent = make_agent(60, cfg, seed=0)
    init = NumpyActor.initial(60, cfg, 0)
    obs = np.random.default_rng(0).normal(size=(5, 60)).astype(np.float32)
    assert np.all(init(obs, True, np.random.default_rng(0)) == 0)          # zero-init: echo + size offset
    with torch.no_grad():
        for p in agent.actor.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    norm = RunningNormalizer((60,))
    norm.update(obs * 3 + 1)
    publish_weights(tmp_path / "weights.pt", agent, norm, version=7)
    pol = load_weights(tmp_path / "weights.pt")
    assert pol.version == 7
    ref = agent.act(norm.normalize(obs), deterministic=True)
    assert np.allclose(pol(obs, True, np.random.default_rng(0)), ref, atol=1e-5)
    a = pol(obs, False, np.random.default_rng(1))
    assert a.shape == (5, 2) and np.all(np.abs(a) <= 1)


def test_replay_reach_sampling():
    from chase.online.learner import OnlineReplay

    r = OnlineReplay(1000, 4, 2, seed=0)
    n = 1000
    ver = np.ones(n, bool)
    unreach = np.ones(n, bool)
    unreach[::50] = False                            # 2 % reachable, like the live data
    d = {"obs": np.arange(n, dtype=np.float32)[:, None].repeat(4, 1), "next_obs": np.zeros((n, 4), np.float32),
         "act": np.zeros((n, 2), np.float32), "rew": np.zeros(n, np.float32), "disc": np.ones(n, np.float32),
         "verified": ver, "unreachable": unreach}
    r.add(d)
    assert r.n_reach_ok == 20
    idx = r.sample_idx(100, verified_only=True, reach_frac=0.5, reach_min=10)
    assert len(idx) == 100 and r.reach_ok[idx[:50]].all()
    idx = r.sample_idx(100, verified_only=True, reach_frac=0.5, reach_min=50)  # too few reachable: plain sampling
    assert r.reach_ok[idx].mean() < 0.2
    # shards without the tag (older runs) count as reachable-unknown -> reachable
    r2 = OnlineReplay(10, 4, 2)
    r2.add({k: v[:5] for k, v in d.items() if k != "unreachable"})
    assert r2.n_reach_ok == 5


def test_learner_warm_start_from_init_from(tmp_path):
    import torch

    from chase.online.common import load_config
    from chase.online.learner import Learner

    cfg = load_config(None, {"learner": {"capacity": 1000}})
    src = Learner(cfg, tmp_path / "src")
    src.agent.n_updates = 1234
    ck = tmp_path / "offline.pt"
    torch.save({"agent": src.agent.state_dict(), "extra": {"normalizer": src.norm.state_dict(), "version": 7,
                                                            "n_ingested": 99}}, ck)
    cfg["learner"]["init_from"] = str(ck)
    dst = Learner(cfg, tmp_path / "dst")
    assert dst.resume() is True
    assert dst.agent.n_updates == 1234 and dst.version == 0 and dst.n_ingested == 0
    cfg["learner"]["init_from"] = str(tmp_path / "missing.pt")
    assert Learner(cfg, tmp_path / "dst2").resume() is False


def test_sac_prior_weight_shrinks_actions_on_flat_critic():
    import torch

    from chase.online.policy import make_agent

    c = {"hidden": [32, 32], "init_log_std": -1.0, "init_alpha": 0.01, "auto_alpha": False, "lr_actor": 1e-3}
    outs = {}
    for w in (0.0, 1.0):
        ag = make_agent(4, dict(c, prior_weight=w), seed=0)
        b = {"obs": torch.randn(64, 4), "next_obs": torch.randn(64, 4), "act": torch.rand(64, 2) * 2 - 1,
             "rew": torch.zeros(64), "disc": torch.full((64,), 0.9), "done": torch.zeros(64)}
        for _ in range(300):
            ag.update(b)
        with torch.no_grad():
            a, _ = ag.actor.sample(b["obs"])
        outs[w] = float(a.pow(2).mean())
    assert outs[1.0] < outs[0.0]
