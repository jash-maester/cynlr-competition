"""Tanh-Gaussian actor: log-prob vs. manual change-of-variables, output range, zero-init flag."""

import torch
from torch.distributions import Normal

from chase.rl.networks import LOG_STD_MAX, LOG_STD_MIN, TanhGaussianActor, TwinQ, mlp


def _manual_logprob(mu: torch.Tensor, log_std: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    a = torch.tanh(u)
    return Normal(mu, log_std.exp()).log_prob(u).sum(-1) - torch.log1p(-a * a).sum(-1)


def test_sample_logprob_matches_manual() -> None:
    torch.manual_seed(0)
    actor = TanhGaussianActor(5, 3, hidden=(32, 32))
    obs = torch.randn(64, 5)
    mu, log_std = actor._dist_params(obs)
    torch.manual_seed(123)
    a, logp = actor.sample(obs)
    torch.manual_seed(123)
    u = mu + log_std.exp() * torch.randn_like(mu)  # same eps as inside sample()
    assert torch.allclose(a, torch.tanh(u), atol=1e-6)
    ref = _manual_logprob(mu, log_std, u)
    assert torch.allclose(logp, ref, atol=1e-4, rtol=1e-4), (logp[:3], ref[:3])


def test_logprob_of_given_action_matches_manual() -> None:
    torch.manual_seed(1)
    actor = TanhGaussianActor(4, 2, hidden=(16,))
    obs = torch.randn(32, 4)
    mu, log_std = actor._dist_params(obs)
    u = mu + log_std.exp() * torch.randn_like(mu)
    a = torch.tanh(u)
    ref = _manual_logprob(mu, log_std, u)
    got = actor.log_prob(obs, a)
    assert torch.allclose(got, ref, atol=1e-3, rtol=1e-3)


def test_logprob_extreme_actions_finite() -> None:
    torch.manual_seed(2)
    actor = TanhGaussianActor(3, 2, hidden=(16,))
    obs = torch.randn(8, 3) * 50.0  # push |u| large
    a, logp = actor.sample(obs)
    assert torch.isfinite(logp).all()
    assert torch.isfinite(actor.log_prob(obs, a)).all()


def test_actor_output_range_and_clamp() -> None:
    torch.manual_seed(3)
    actor = TanhGaussianActor(6, 2, hidden=(64, 64))
    obs = torch.randn(256, 6) * 10
    a_stoch, _ = actor.sample(obs)
    a_det, lp = actor.sample(obs, deterministic=True)
    assert lp is None
    assert (a_stoch.abs() <= 1.0).all() and (a_det.abs() <= 1.0).all()
    assert torch.allclose(actor(obs), a_det)
    _, log_std = actor._dist_params(obs)
    assert (log_std >= LOG_STD_MIN).all() and (log_std <= LOG_STD_MAX).all()


def test_zero_init_gives_zero_mean_action() -> None:
    torch.manual_seed(4)
    actor = TanhGaussianActor(7, 3, hidden=(32, 32), last_layer_zero_init=True, init_log_std=-1.0)
    obs = torch.randn(100, 7)
    assert torch.allclose(actor(obs), torch.zeros(100, 3))
    _, log_std = actor._dist_params(obs)
    assert torch.allclose(log_std, torch.full_like(log_std, -1.0))
    a, _ = actor.sample(obs)
    assert a.mean().abs() < 0.1  # stochastic samples are centred at 0


def test_mlp_and_twinq_shapes() -> None:
    net = mlp(4, (8, 8), 2, "relu", layer_norm=True)
    assert net(torch.zeros(3, 4)).shape == (3, 2)
    q = TwinQ(4, 2, hidden=(16, 16))
    q1, q2 = q(torch.zeros(5, 4), torch.zeros(5, 2))
    assert q1.shape == (5,) and q2.shape == (5,)
    # the two heads are independent
    assert not torch.equal(q1, q2) or not torch.equal(q.q1[0].weight, q.q2[0].weight)
