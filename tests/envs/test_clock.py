"""Command clock: steps at the configured period, one 'P' per step, packets ingested in order, none lost,
oracle on the clock is exact at (500, 10) in ideal (up to clamp-unreachable targets)."""
from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from chase.envs.chase_env import ChaseEnv
from chase.envs.policies import EchoPolicy, oracle_base
from chase.sim.core import MS
from tests.envs.conftest import make_env, rollout


class RecordingController:
    """Records every observe / command call with its timestamp (the fake of INTERFACES.md's protocol)."""

    name = "recording"

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.cfg = None

    def reset(self, cfg) -> None:
        self.cfg = cfg
        self.calls = [("reset", cfg.speed, cfg.size)]

    def observe(self, t_us, gx, gy, f8, f9, ex, ey) -> None:
        self.calls.append(("observe", t_us, gx, gy, f8, f9, ex, ey))

    def command(self, t_us) -> tuple[int, int]:
        self.calls.append(("command", t_us))
        obs = [c for c in self.calls if c[0] == "observe"]
        gx, gy = (obs[-1][2], obs[-1][3]) if obs else (0, 0)
        return gx + 100, gy + 50

    def diagnostics(self) -> dict:
        return {"n_obs": sum(c[0] == "observe" for c in self.calls), "last_t": self.calls[-1][1]}


def _run(env, n, seed=3):
    obs, info0 = env.reset(seed=seed)
    infos = [info0]
    pol = EchoPolicy()
    for _ in range(n):
        obs, _r, _t, _tr, info = env.step(pol.act(obs, env))
        infos.append(info)
    return infos


@pytest.mark.parametrize("period_ms", [5.5, 20.0, 3.0])
def test_steps_at_the_configured_period_one_command_per_step_no_packet_lost(period_ms):
    B = 4
    ctrls = [RecordingController() for _ in range(B)]
    # guard off: exactly one 'P' per slot is the contract under test (the guard withholds some: test_guard.py)
    env = make_env("ideal", speed=200, size=50, B=B, command_clock_ms=period_ms, action_mode="controller",
                   controllers=ctrls, inflight_guard=False)
    n = 150
    infos = _run(env, n)
    tw = env.backend.twin
    period_us = round(period_ms * MS)
    t0 = infos[0]["t_now"]
    # steps land exactly on the client's clock: t_k = t_0 + k * period (ideal: no jitter option set)
    for k, info in enumerate(infos):
        assert np.array_equal(info["t_now"], t0 + k * period_us), k
        assert np.array_equal(info["t_send_next"], info["t_now"] + 300)  # ideal client_compute = 0.3 ms
    # exactly one 'P' per step (+ the 'C' on connect), whatever the packet rate
    assert (tw.seq_counter == n + 1).all()
    assert (tw.n_pkts_sent >= 1).all()
    # every packet the twin delivered up to the last slot was ingested, in arrival order, none lost / duplicated
    n_ingested = np.array([sum(c[0] == "observe" for c in ctrl.calls) for ctrl in ctrls])
    assert np.array_equal(n_ingested, env.obs_builder.n_pkt)
    assert np.array_equal(n_ingested, tw.n_pkts_sent - tw.pq_count)  # ideal: no drops / dups
    left = tw.pq_count > 0  # what is left in flight arrives after the last slot
    assert (tw.pq_t[np.arange(B), tw.pq_head][left] > infos[-1]["t_now"][left]).all()
    per_step = np.stack([i["n_pkt_step"] for i in infos[1:]])
    assert per_step.sum(axis=0).tolist() == (n_ingested - 1).tolist()  # -1: the reset packet
    expect = period_ms / 6.5  # packets per step at the ideal 6.5 ms TX period
    assert np.all((per_step >= np.floor(expect)) & (per_step <= np.ceil(expect)))
    for ctrl, b in zip(ctrls, range(B)):
        ts = [c[1] for c in ctrl.calls if c[0] == "observe"]
        assert all(b_ < a_ for b_, a_ in pairwise(ts))  # strictly increasing arrival times
        # each observed packet arrived at or before the slot in which it was ingested, after the previous one
        cmd_ts = [c[1] for c in ctrl.calls if c[0] == "command"]
        assert len(cmd_ts) == n
        assert cmd_ts == (t0[b] + np.arange(n) * period_us + 300).tolist()
    # the observation's age features are relative to the slot, not the packet
    st = env.state
    assert (st.t_now >= env.obs_builder.t_last_pkt).all()


def test_clock_jitter_keeps_steps_causal_and_reproducible():
    env = make_env("nominal", B=3, command_clock_ms=5.5, command_clock_jitter_ms=0.5)
    infos = _run(env, 200, seed=11)
    t = np.stack([i["t_now"] for i in infos])
    assert (np.diff(t, axis=0) >= 1).all()
    d = np.diff(t, axis=0) / MS
    assert 4.0 < d.mean() < 7.0 and d.std() > 0.1
    env2 = make_env("nominal", B=3, command_clock_ms=5.5, command_clock_jitter_ms=0.5)
    infos2 = _run(env2, 200, seed=11)
    assert np.array_equal(t, np.stack([i["t_now"] for i in infos2]))


def test_packet_driven_mode_is_unchanged():
    env = make_env("ideal", B=2)
    infos = _run(env, 50)
    assert (np.stack([i["n_pkt_step"] for i in infos[1:]]) == 1).all()
    t = np.stack([i["t_now"] for i in infos])
    assert np.allclose(np.diff(t, axis=0), 6500)  # one step per packet at the ideal TX period
    assert np.array_equal(env.obs_builder.t_now, env.obs_builder.t_last_pkt)


def test_oracle_on_the_command_clock_is_exact_at_500_10_in_ideal():
    """One command per 5.5 ms tick: 0 % on every tick whose target is reachable.  Path 0 starts in the pane
    corner where the on-target blue top-left (green + Sg - Sb = 28 - 14) is clamped by the app -> those ticks
    are unreachable for any policy and are the only flags."""
    B = 4
    # guard off: one command per tick is what makes it exact.  With the (default) guard the ack-based count
    # occasionally holds a slot back even in ideal (a command is acknowledged only by the next packet, up to
    # ~2 slots later), which costs a few ticks per path at N = 500 -- checked below, still ~1 %.
    env = ChaseEnv(n_envs=B, profile="ideal", speed=500, size=10, command_clock_ms=5.5, action_mode="residual",
                   base_fn=oracle_base, inflight_guard=False)
    errs, infos, _ = rollout(env, "oracle", 3200, seed=100_000)
    assert len(errs) >= 8
    e = np.asarray(errs)
    assert (e[B:] <= 0.5).all() and np.median(e[B:]) == 0.0, e  # after the corner path: exact
    assert (infos[-1]["pending_cmds"] == 0).all()  # 5.5 ms >= the 5 ms RX apply floor: no backlog
    env_g = ChaseEnv(n_envs=B, profile="ideal", speed=500, size=10, command_clock_ms=5.5, action_mode="residual",
                     base_fn=oracle_base)
    errs_g, infos_g, _ = rollout(env_g, "oracle", 3200, seed=100_000)
    assert np.median(errs_g[B:]) < 1.0 and np.mean(errs_g[B:]) < 3.0, errs_g
    assert np.stack([i["withheld"] for i in infos_g]).mean() < 0.05
    # for comparison the packet-driven oracle has a floor of ~14 % on this cell
    env_p = ChaseEnv(n_envs=B, profile="ideal", speed=500, size=10, action_mode="residual", base_fn=oracle_base)
    errs_p, _, _ = rollout(env_p, "oracle", 2800, seed=100_000)
    assert np.mean(errs_p) > 5.0


def test_period_below_the_rx_floor_backs_up_the_queue_in_nominal():
    # unguarded (inflight_guard=False): commands arrive faster than the app applies them
    env = make_env("nominal", speed=500, size=10, B=4, command_clock_ms=4.0, inflight_guard=False)
    infos = _run(env, 1500, seed=5)
    pend = np.stack([i["pending_cmds"] for i in infos])
    assert pend[-300:].mean() > 5.0
    env2 = make_env("nominal", speed=500, size=10, B=4, command_clock_ms=5.5, inflight_guard=False)
    infos2 = _run(env2, 1500, seed=5)
    assert np.stack([i["pending_cmds"] for i in infos2])[-300:].mean() < 0.5
    # the default guard (min_send 5 ms, max_inflight 1) keeps even a 4 ms clock's queue bounded
    env3 = make_env("nominal", speed=500, size=10, B=4, command_clock_ms=4.0)
    infos3 = _run(env3, 1500, seed=5)
    assert np.stack([i["backlog"] for i in infos3]).max() <= 2
    assert np.stack([i["withheld"] for i in infos3]).mean() > 0.1
