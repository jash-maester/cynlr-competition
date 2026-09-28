"""ExploreSchedule (chase/online/explore.py): decay, re-arm on a hit-rate drop, tolerance-based cap."""
import numpy as np

from chase.online.explore import ExploreSchedule
from chase.online.policy import NumpyActor


def _feed(es, t0, t1, rate, rng, dt=0.016, err=5.0):
    t = t0
    while t < t1:
        h = rng.random() < rate
        es.on_packet(t, h, (err, err) if h else None)
        t += dt
    return t


def test_decay_and_rearm():
    rng = np.random.default_rng(0)
    es = ExploreSchedule(t_decay_s=10.0, k_min=0.3)
    t = _feed(es, 0.0, 60.0, 0.98, rng)
    assert abs(es.k(t) - 0.3) < 0.01 and es.n_rearms == 0       # stable: decayed to k_min, no re-arm
    t = _feed(es, t, t + 4.0, 0.5, rng)                           # change: hit rate collapses
    assert es.n_rearms >= 1 and es.k(t) > 0.6                     # re-armed: explore again
    t = _feed(es, t, t + 60.0, 0.98, rng)
    assert es.k(t) < 0.35                                         # settles again


def test_tolerance_cap():
    rng = np.random.default_rng(1)
    es = ExploreSchedule(cap_frac=0.1, tol_fallback_px=37.6)
    assert abs(es.max_noise_px() - 3.76) < 1e-6                  # fallback before data
    t = 0.0
    for _ in range(800):                                          # hits with errors up to ~4 px: tight tolerance
        es.on_packet(t, True, (rng.uniform(-4, 4), rng.uniform(-4, 4)))
        t += 0.016
    assert es.tolerance_px() < 5 and es.max_noise_px() < 0.5


def test_policy_noise_scale_and_cap():
    pol = NumpyActor.initial(8, {"hidden": [16, 16], "init_log_std": -1.0}, seed=0)
    rng = np.random.default_rng(0)
    obs = np.zeros(8)
    full = np.std([pol(obs, False, rng)[0] for _ in range(2000)])
    half = np.std([pol(obs, False, rng, noise_scale=0.5)[0] for _ in range(2000)])
    capped = np.std([pol(obs, False, rng, max_std=0.01)[0] for _ in range(2000)])
    assert half < 0.6 * full and capped < 0.02


def test_tolerance_relaxes_when_hits_vanish():
    rng = np.random.default_rng(2)
    es = ExploreSchedule(tol_fallback_px=37.6, lost_rate=0.2)
    t = 0.0
    for _ in range(600):
        es.on_packet(t, True, (rng.uniform(-3, 3), rng.uniform(-3, 3)))
        t += 0.016
    assert es.tolerance_px() < 5
    for _ in range(200):                      # a blind change: no hits at all
        es.on_packet(t, False, None)
        t += 0.016
    assert es.tolerance_px() == 37.6
