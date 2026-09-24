"""Replay buffer: wraparound, sampling shapes/devices, n-step returns across an episode boundary."""

import numpy as np
import torch

from chase.rl.replay import ReplayBuffer


def _step(B: int, t: int, obs_dim: int = 2, act_dim: int = 1):
    obs = np.full((B, obs_dim), float(t), np.float32) + np.arange(B)[:, None] * 100
    act = np.full((B, act_dim), float(t) / 10, np.float32)
    rew = np.full(B, float(t), np.float32)
    nxt = obs + 1
    return obs, act, rew, nxt


def test_wraparound_and_shapes() -> None:
    B, cap = 2, 10
    buf = ReplayBuffer(cap, (2,), (1,), n_envs=B, n_step=1, gamma=0.5, seed=0)
    for t in range(7):  # 14 transitions into a 10-slot buffer
        obs, act, rew, nxt = _step(B, t)
        buf.add(obs, act, rew, nxt, np.zeros(B))
    assert len(buf) == cap
    assert buf.ptr == 4
    # the newest 10 transitions are t=2..6 (two per step); slot layout after wrap: ptr..end, 0..ptr-1
    stored_rews = sorted(buf.rew.tolist())
    assert stored_rews == sorted([float(t) for t in range(2, 7) for _ in range(B)])
    # slots 0..3 hold t=5,5,6,6 (the last two writes)
    assert buf.rew[:4].tolist() == [5.0, 5.0, 6.0, 6.0]
    assert np.allclose(buf.disc, 0.5)
    batch = buf.sample(32, "cpu")
    assert batch["obs"].shape == (32, 2) and batch["next_obs"].shape == (32, 2)
    assert batch["act"].shape == (32, 1)
    for k in ("rew", "done", "disc"):
        assert batch[k].shape == (32,)
        assert batch[k].dtype == torch.float32
    assert torch.allclose(batch["next_obs"], batch["obs"] + 1)


def test_sampling_is_seeded() -> None:
    a = ReplayBuffer(100, (1,), (1,), 1, seed=7)
    b = ReplayBuffer(100, (1,), (1,), 1, seed=7)
    for t in range(50):
        for buf in (a, b):
            buf.add(np.array([[t]]), np.zeros((1, 1)), np.array([t]), np.array([[t + 1]]), np.zeros(1))
    assert torch.equal(a.sample(16)["rew"], b.sample(16)["rew"])


def test_nstep_returns_with_episode_boundary() -> None:
    gamma, n = 0.5, 3
    buf = ReplayBuffer(100, (1,), (1,), n_envs=1, n_step=n, gamma=gamma)

    def add(t: int, term: bool = False, trunc: bool = False) -> None:
        r = float(t + 1)  # rewards 1, 2, 3, ...
        buf.add(np.array([[t]]), np.array([[t]]), np.array([r]), np.array([[t + 1]]),
                np.array([float(term)]), np.array([term or trunc]))

    add(0)
    add(1)
    assert len(buf) == 0  # window not full yet
    add(2, term=True)  # terminal: flush t0 (3 rewards), t1 (2), t2 (1), all bootstrapping off obs 3 with done=1
    assert len(buf) == 3
    assert np.allclose(buf.rew[:3], [1 + 0.5 * 2 + 0.25 * 3, 2 + 0.5 * 3, 3])
    assert np.allclose(buf.disc[:3], [gamma**3, gamma**2, gamma])
    assert np.allclose(buf.done[:3], 1.0)
    assert np.allclose(buf.obs[:3, 0], [0, 1, 2])
    assert np.allclose(buf.act[:3, 0], [0, 1, 2])
    assert np.allclose(buf.next_obs[:3, 0], 3)
    add(3)
    add(4)
    assert len(buf) == 3  # new episode, window filling
    add(5)  # window [3,4,5] full: emit t3 with next_obs = obs 6, not done
    assert len(buf) == 4
    assert np.isclose(buf.rew[3], 4 + 0.5 * 5 + 0.25 * 6)
    assert np.isclose(buf.disc[3], gamma**3) and buf.done[3] == 0.0
    assert buf.next_obs[3, 0] == 6
    add(6, trunc=True)  # truncation: flush t4, t5, t6 with done=0 (bootstrap allowed) off obs 7
    assert len(buf) == 7
    assert np.allclose(buf.rew[4:7], [5 + 0.5 * 6 + 0.25 * 7, 6 + 0.5 * 7, 7])
    assert np.allclose(buf.disc[4:7], [gamma**3, gamma**2, gamma])
    assert np.allclose(buf.done[4:7], 0.0)
    assert np.allclose(buf.next_obs[4:7, 0], 7)
    assert all(len(p) == 0 for p in buf._pending)


def test_nstep_streams_independent() -> None:
    buf = ReplayBuffer(100, (1,), (1,), n_envs=2, n_step=2, gamma=1.0)
    B = 2
    buf.add(np.zeros((B, 1)), np.zeros((B, 1)), np.array([1.0, 10.0]), np.ones((B, 1)), np.zeros(B))
    # env 0 continues, env 1 terminates
    buf.add(np.ones((B, 1)), np.zeros((B, 1)), np.array([2.0, 20.0]), np.full((B, 1), 2.0),
            np.array([0.0, 1.0]))
    assert len(buf) == 3
    rews = sorted(buf.rew[:3].tolist())
    assert rews == [3.0, 20.0, 30.0]
