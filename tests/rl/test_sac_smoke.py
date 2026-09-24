"""SAC smoke tests: one update on random data, Polyak step size, save/load, TorchScript actor parity."""

import copy

import numpy as np
import torch

from chase.rl.normalizer import RunningNormalizer
from chase.rl.sac import SAC, SACConfig, polyak_distance


def _random_batch(n: int, obs_dim: int, act_dim: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {
        "obs": torch.randn(n, obs_dim, generator=g),
        "act": torch.rand(n, act_dim, generator=g) * 2 - 1,
        "rew": torch.randn(n, generator=g),
        "next_obs": torch.randn(n, obs_dim, generator=g),
        "done": (torch.rand(n, generator=g) < 0.1).float(),
        "disc": torch.full((n,), 0.99),
    }


def test_update_runs_and_targets_move_by_tau() -> None:
    torch.manual_seed(0)
    cfg = SACConfig(hidden=(32, 32), tau=0.05)
    agent = SAC(4, 2, cfg)
    old_target = copy.deepcopy(agent.critic_target)
    old_critic = copy.deepcopy(agent.critic)
    assert polyak_distance(agent.critic, agent.critic_target) == 0.0
    stats = agent.update(_random_batch(64, 4, 2))
    for k, v in stats.items():
        assert np.isfinite(v), k
    assert agent.n_updates == 1
    # target_new == (1 - tau) * target_old + tau * critic_new (critic_new is post-step)
    for p_new, p_old, p_c in zip(
        agent.critic_target.parameters(), old_target.parameters(), agent.critic.parameters()
    ):
        expected = (1 - cfg.tau) * p_old + cfg.tau * p_c
        assert torch.allclose(p_new, expected, atol=1e-6)
    assert polyak_distance(agent.critic, old_critic) > 0.0  # critic actually moved
    assert polyak_distance(agent.critic_target, old_target) > 0.0


def test_alpha_moves_toward_target_entropy() -> None:
    torch.manual_seed(0)
    agent = SAC(3, 1, SACConfig(hidden=(16,), target_entropy=-1.0, lr_alpha=1e-2))
    a0 = agent.alpha
    for _ in range(5):
        agent.update(_random_batch(32, 3, 1))
    assert agent.alpha != a0


def test_act_shapes_and_range() -> None:
    agent = SAC(5, 2, SACConfig(hidden=(16,)))
    a = agent.act(np.zeros(5, np.float32), deterministic=True)
    assert a.shape == (2,)
    ab = agent.act(np.zeros((7, 5), np.float32))
    assert ab.shape == (7, 2) and (np.abs(ab) <= 1).all()


def test_save_load_roundtrip(tmp_path) -> None:
    torch.manual_seed(1)
    agent = SAC(4, 2, SACConfig(hidden=(16, 16)))
    agent.update(_random_batch(32, 4, 2))
    obs = np.random.default_rng(0).standard_normal((5, 4)).astype(np.float32)
    ref = agent.act(obs, deterministic=True)
    agent.save(tmp_path / "ckpt.pt", extra={"note": 1})
    loaded, extra = SAC.from_checkpoint(tmp_path / "ckpt.pt")
    assert extra == {"note": 1}
    assert np.allclose(loaded.act(obs, deterministic=True), ref)
    assert loaded.alpha == agent.alpha and loaded.n_updates == 1


def test_torchscript_actor_matches_eager(tmp_path) -> None:
    torch.manual_seed(2)
    agent = SAC(6, 2, SACConfig(hidden=(32, 32)))
    agent.update(_random_batch(32, 6, 2))
    norm = RunningNormalizer((6,))
    norm.update(np.random.default_rng(1).standard_normal((100, 6)) * 3 + 1)
    path = tmp_path / "actor.pt"
    agent.export_torchscript(path, norm)
    scripted = torch.jit.load(str(path))
    raw = np.random.default_rng(2).standard_normal((10, 6)).astype(np.float32)
    eager = agent.act(norm.normalize(raw), deterministic=True)
    with torch.inference_mode():
        out = scripted(torch.as_tensor(raw)).numpy()
    assert np.allclose(out, eager, atol=1e-5)
    single = scripted(torch.as_tensor(raw[:1]))
    assert single.shape == (1, 2)
