"""Client-side in-flight guard in ChaseEnv (``inflight_guard``): the same ``AckGuard`` the classical grid and
``scripts/run_live.py`` use.  Without it the harsh profile's 5-8 ms RX floor backs the app's command queue up
without bound on a 5.5 ms command clock (wf4: even the oracle scored ~99 %)."""
from __future__ import annotations

import numpy as np
import pytest

from chase.classical import registry
from chase.classical.eval_grid import AckGuard
from chase.envs.chase_env import ChaseEnv
from chase.envs.collector import AlignedCollector
from chase.envs.policies import oracle_base
from chase.envs.reward import RewardAligner


def _lead_env(profile: str, guard, B: int = 4, **kw) -> ChaseEnv:
    tuned = registry.load_tuned() or None
    return ChaseEnv(n_envs=B, profile=profile, speed=200, size=50, command_clock_ms=5.5, inflight_guard=guard,
                    action_mode="controller",
                    controllers=lambda: registry.make("lead", profile=profile, tuned=tuned), **kw)


def _oracle_env(profile: str, guard, B: int = 4, **kw) -> ChaseEnv:
    return ChaseEnv(n_envs=B, profile=profile, speed=200, size=50, command_clock_ms=5.5, inflight_guard=guard,
                    action_mode="residual", base_fn=oracle_base, **kw)


def _run(env: ChaseEnv, n: int, seed: int):
    env.reset(seed=seed)
    a = None if env.action_mode == "controller" else np.zeros((env.B, env.act_dim))
    backlog, withheld, errs, infos = [], [], [], []
    for _ in range(n):
        _o, _r, _te, _tr, info = env.step(a)
        backlog.append(info["backlog"])
        withheld.append(info["withheld"])
        errs += [e for _b, _p, e, _n in info["path_done"]]
        infos.append(info)
    return np.stack(backlog), np.stack(withheld), np.asarray(errs), infos


def test_default_on_with_the_command_clock_off_packet_driven():
    assert ChaseEnv(n_envs=2, profile="ideal", command_clock_ms=5.5).guard_on
    assert not ChaseEnv(n_envs=2, profile="ideal").guard_on
    assert not ChaseEnv(n_envs=2, profile="ideal", command_clock_ms=5.5, inflight_guard=False).guard_on
    assert ChaseEnv(n_envs=2, profile="ideal", inflight_guard=True).guard_on
    env = ChaseEnv(n_envs=2, profile="ideal", command_clock_ms=5.5, max_inflight=2, min_send_ms=4.0)
    assert all(isinstance(g, AckGuard) and g.max_inflight == 2 and g.min_send_ms == 4.0 for g in env.guards)


def test_guard_keeps_the_harsh_backlog_bounded_over_5k_steps():
    """The deployed configuration (lead controller: its own in-flight count, exactly like run_live / eval_grid):
    the app's queue (ground truth ``info["backlog"]``) never exceeds max_inflight + 1; unguarded it hits the
    twin's queue cap."""
    bl_off, *_ = _run(_lead_env("harsh", False), 1500, seed=100_000)
    assert bl_off.max() >= 50
    bl, wh, errs, infos = _run(_lead_env("harsh", None), 5000, seed=100_000)
    assert bl.max() <= 1 + 1, np.bincount(bl.ravel())
    assert 0.05 < wh.mean() < 0.5  # 5-8 ms RX floor vs 5.5 ms slots: the guard withholds a fifth of the slots
    assert np.isfinite(errs).all() and errs.mean() < 30.0
    assert all(i["withheld"].dtype == bool and i["guard_inflight"].shape == (4,) for i in infos[:5])


def test_ack_only_guard_bounds_the_oracle_backlog_in_harsh():
    """No controller estimator -> the AckGuard's own packet acknowledgements.  A queue of *identical* commands is
    drained one per packet in its count (AckGuard docstring); with a TX period below the RX floor (harsh draws
    both) that briefly undercounts while the oracle holds a still target, so the bound is max_inflight + 1 on
    >= 99.9 % of env-steps with rare excursions of a few commands (unguarded: the 256-command queue cap)."""
    bl, wh, errs, _ = _run(_oracle_env("harsh", None, B=8), 5000, seed=100_000)
    assert (bl <= 2).mean() >= 0.999 and bl.max() <= 6, np.bincount(bl.ravel())
    assert wh.any() and errs.mean() < 10.0  # was ~70-99 % without the guard


@pytest.mark.parametrize("max_inflight", [2])
def test_max_inflight_is_respected(max_inflight):
    bl, *_ = _run(_lead_env("harsh", None, max_inflight=max_inflight), 2000, seed=100_001)
    assert bl.max() <= max_inflight + 1


def test_withheld_steps_send_nothing_and_inherit_the_active_commands_reward():
    env = _oracle_env("harsh", None, B=4)
    obs, _ = env.reset(seed=100_002)
    tw = env.backend.twin
    col = AlignedCollector(_NullBuffer(), env.B, batched=False)
    n_sent = tw.seq_counter.copy()
    rewards: dict[tuple[int, int], tuple[float, int]] = {}
    withheld_ids: set[tuple[int, int]] = set()
    sent_by_step: dict[tuple[int, int], tuple[int, int]] = {}
    for _ in range(3000):
        prev_cmd = env.last_cmd.copy()
        nobs, _r, _te, _tr, info = env.step(np.zeros((env.B, 2)))
        wh = info["withheld"]
        # a withheld step puts nothing on the wire and keeps the previous command
        assert np.array_equal(tw.seq_counter, n_sent + ~wh)
        n_sent = tw.seq_counter.copy()
        assert np.array_equal(info["cmd"][wh], prev_cmd[wh])
        for b in np.flatnonzero(wh):
            withheld_ids.add((int(b), int(info["step_id"][b])))
        for b in range(env.B):
            sent_by_step[(b, int(info["step_id"][b]))] = tuple(info["cmd"][b])
        for b, step, r, n in info["aligned"]:
            rewards[(b, step)] = (r, n)
        col.on_step(obs, np.zeros((env.B, 2)), nobs, info)
        obs = nobs
    assert withheld_ids
    finals = [k for k in withheld_ids if k in rewards]
    assert len(finals) > 0.9 * len(withheld_ids)
    assert all(rewards[k][1] == 0 for k in finals)  # never active themselves
    # every withheld step inherits the reward of the last sent command (the one that stayed active) when that
    # command was scored: same reward as the preceding non-withheld step of the same env
    checked = 0
    for b, s in sorted(finals):
        p = s - 1
        while (b, p) in withheld_ids:
            p -= 1
        if (b, p) in rewards and rewards[(b, p)][1] > 0:
            assert rewards[(b, s)][0] == pytest.approx(rewards[(b, p)][0])
            checked += 1
    assert checked > 0.5 * len(finals)
    assert env.aligner.n_withheld == len([k for k in rewards if k in withheld_ids])
    assert col.n_missing == 0


def test_controllers_are_not_asked_for_withheld_sends():
    """Like run_live's ControllerDriver: a withheld send never reaches ``controller.command``."""
    env = _lead_env("harsh", None, B=2)
    env.reset(seed=100_004)
    n_cmd0 = env.bank.n_command
    n_wh = 0
    for _ in range(600):
        _o, _r, _te, _tr, info = env.step(None)
        n_wh += int(info["withheld"].sum())
    assert n_wh > 0
    assert env.bank.n_command - n_cmd0 == 600 * 2 - n_wh
    # the controllers' own command logs saw exactly the commands that went on the wire
    tw = env.backend.twin
    for b, c in enumerate(env.bank.controllers):
        assert c.delay.seq_next == int(tw.seq_counter[b]) - 1  # - the 'C' on connect


def test_guard_obs_flag_appends_two_features_only_when_asked():
    base = ChaseEnv(n_envs=2, profile="nominal", command_clock_ms=5.5)
    flag = ChaseEnv(n_envs=2, profile="nominal", command_clock_ms=5.5, guard_obs=True)
    assert flag.obs_dim == base.obs_dim + 2
    assert flag.feature_names()[-2:] == ["guard_inflight", "guard_send_ok"]
    obs, _ = flag.reset(seed=1)
    assert obs.shape == (2, flag.obs_dim) and np.all(obs[:, -1] == 1.0)


def test_reward_aligner_withheld_before_the_active_command_closes():
    al = RewardAligner(1, 0.0, np.array([10.0]))
    al.register([5], [0], [0])
    al.register([5], [1], [0], withheld=[True])   # withheld while 5 is the last command sent
    al.register([6], [2], [0])
    tick = np.dtype([("env", np.int32), ("seq", np.int64), ("flag", np.bool_), ("dx", np.float32),
                     ("dy", np.float32)])
    c5 = [np.array([(0, 5, True, 0.0, 0.0)], tick), np.array([(0, 5, False, 0.0, 0.0)], tick)]  # one tick/chunk
    c6 = np.array([(0, 6, False, 0.0, 0.0)], tick)
    assert al.update(c5, []) == []
    out = al.update([c6], [])
    assert out == [(0, 0, -0.5, 2), (0, 1, -0.5, 0)]
    assert al.n_withheld == 1 and al.n_never_active == 0


class _NullBuffer:
    def add(self, *a, **k) -> None:
        return None
