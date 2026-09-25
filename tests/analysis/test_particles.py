"""Particle filter of the active-sensing study (chase/analysis/particles.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from chase.analysis.particles import (
    JunctionPF,
    SplineTable,
    flag_prob,
    inside_limit,
    make_particles,
    sample_prior_seeds,
)
from chase.sim import bounds, path

ROOT = Path(__file__).resolve().parents[2]
PANE = (1520, 1170)


@pytest.fixture(scope="module")
def scoring():
    return yaml.safe_load((ROOT / "configs" / "spec.yaml").read_text())["scoring"]


@pytest.fixture(scope="module")
def table100():
    return SplineTable(100, K=48, grid=128)


def _drawn(seeds, n, K=48):
    """The app's first K drawn greens for these seeds (chase.sim.path + round + clip, as VecTwin draws them)."""
    p = path.path_from_seeds(np.asarray(seeds, np.int32), n, path.PathParams(*PANE)).path
    g = path.round_half_even(p[1:1 + K])
    return np.clip(g, 28, np.array(PANE) - 28)


def test_table_replicates_the_generator(table100):
    rng = np.random.default_rng(0)
    seeds = sample_prior_seeds(rng, (640, 480), 100, *PANE)
    fp = table100.first_points(seeds)
    err = []
    for s in range(len(seeds)):
        exact = path.path_from_seeds(seeds[s].astype(np.int32), 100, path.PathParams(*PANE)).path[1:49]
        err.append(np.abs(exact - fp[s]).max())
    assert max(err) < 0.25 and np.median(err) < 0.06
    _s, pts = make_particles(np.random.default_rng(0), (640, 480), table100, 100, *PANE)
    diff = np.stack([np.abs(_drawn(seeds[s], 100) - pts[s]) for s in range(100)])
    assert diff.max() <= 1 and np.mean(diff == 0) > 0.97  # 1 px only where the exact value is on a rounding edge


@pytest.mark.parametrize("strict", [True, False])
def test_flag_likelihood_matches_the_scoring_rule(scoring, strict):
    rng = np.random.default_rng(1)
    for speed, size in [(100, 10), (200, 50), (300, 25), (500, 10), (500, 100), (137, 63.3)]:
        T = bounds.tolerance(speed, size, scoring)
        sg = bounds.green_size(size)
        pg = rng.integers(0, 1500, size=(4000, 2))
        pb = pg - (sg - 20) + rng.integers(-60, 61, size=(4000, 2))  # around the target, both sides of the box
        fx, fy = bounds.flags(pg, pb, sg, 20, T, strict)
        px, py = flag_prob(pg, pb, sg, 20, T, strict)  # sigma = eps = 0: the exact rule
        assert np.array_equal(px.astype(bool), fx) and np.array_equal(py.astype(bool), fy)
        sx, sy = flag_prob(pg, pb, sg, 20, T, strict, sigma=0.1)  # smoothed at the integer mid-point
        assert np.all(np.abs(sx - fx) < 1e-6) and np.all(np.abs(sy - fy) < 1e-6)
        ex, _ = flag_prob(pg, pb, sg, 20, T, strict, eps=0.1)
        assert np.allclose(ex, np.where(fx, 0.95, 0.05))
        # inside_limit is the largest unflagged |Pg - c|
        lim = inside_limit(T, strict)
        c = np.array([700, 500])
        on = bounds.flags(c + [lim, 0], c + (sg - 20), sg, 20, T, strict)
        off = bounds.flags(c + [lim + 1, 0], c + (sg - 20), sg, 20, T, strict)
        assert not bool(on[0]) and bool(off[0])


def _truth(rng, p0, n=100):
    seeds = sample_prior_seeds(rng, p0, 1, *PANE)[0]
    return seeds, _drawn(seeds, n)


def test_snapshots_concentrate_the_posterior_on_the_true_seeds(table100):
    rng = np.random.default_rng(3)
    p0 = (700, 520)
    gains, errs, prior_errs = [], [], []
    for trial in range(6):
        true_seeds, g = _truth(rng, p0)
        seeds, pts = make_particles(np.random.default_rng(100 + trial), p0, table100, 4096, *PANE)
        pf = JunctionPF(pts, 6, 22.8, seeds=seeds)
        d_prior = np.sum(pf.w * np.linalg.norm(seeds[:, 1] - true_seeds[1], axis=1))
        prior_errs.append(np.linalg.norm(pf.moments(30)[0] - g[30]))
        for k in (3, 10, 17):  # three stale snapshots, one per ~39 ms
            pf.condition_snapshot(k, g[k])
        d_post = np.sum(pf.w * np.linalg.norm(seeds[:, 1] - true_seeds[1], axis=1))
        gains.append(d_post / d_prior)
        m, _sd = pf.moments(30)
        errs.append(np.linalg.norm(m - g[30]))
        assert pf.entropy() < np.log2(4096) - 4
    assert np.median(gains) < 0.25  # the first seed (direction and speed of segment 1) is pinned down
    # and the green 13 ticks after the last snapshot is predicted to ~10 px (prior: ~200 px; box ±45 px)
    assert np.median(errs) < 15.0 and np.median(errs) < 0.15 * np.median(prior_errs)


def test_flags_alone_carry_information(table100):
    """A box held at p0 + an offset: the flag sequence alone moves the posterior towards the truth."""
    rng = np.random.default_rng(5)
    p0 = (760, 600)
    T, sg = 22.8, 6
    wins = 0
    for trial in range(8):
        _ts, g = _truth(rng, p0)
        seeds, pts = make_particles(np.random.default_rng(200 + trial), p0, table100, 4096, *PANE)
        pf = JunctionPF(pts, sg, T, seeds=seeds)  # default soft likelihood
        hard = JunctionPF(pts, sg, T, seeds=seeds, kappa=0.0, sigma_min=1e-6, eps=0.0)  # exact rule
        prior_err = np.linalg.norm(pf.moments(12)[0] - g[12])
        c = np.array(p0) + np.array([20, -20])
        pb = c + (sg - 20)
        for k in range(10):
            fx, fy = bounds.flags(g[k], pb, sg, 20, T, True)
            pf.condition_flags(k, pb, bool(fx), bool(fy))
            hard.condition_flags(k, pb, bool(fx), bool(fy))
        # exact rule: particles contradicting an observed flag pair lose all weight
        pxs, pys = flag_prob(pts[:, :10], pb, sg, 20, T, True)
        obs = np.array([bounds.flags(g[k], pb, sg, 20, T, True) for k in range(10)])
        ok = np.all((pxs.astype(bool) == obs[None, :, 0]) & (pys.astype(bool) == obs[None, :, 1]), axis=1)
        if ok.any():
            assert hard.w[~ok].sum() < 1e-6
        wins += np.linalg.norm(pf.moments(12)[0] - g[12]) < prior_err
    assert wins >= 6


def test_choose_maximises_posterior_p_inside(table100):
    seeds, pts = make_particles(np.random.default_rng(9), (700, 500), table100, 1024, *PANE)
    pf = JunctionPF(pts, 6, 22.8, seeds=seeds)
    for k in (0, 6, 14):
        c, info = pf.choose([(k, 1.0)])
        assert info["p_in"] == pytest.approx(pf.p_inside(k, c))
        # no integer shift of the chosen target does better
        best = max(pf.p_inside(k, c + np.array([dx, dy])) for dx in (-8, -3, 0, 3, 8) for dy in (-8, -3, 0, 3, 8))
        assert info["p_in"] >= best - 0.02
        _c2, info2 = pf.choose_voi([(k, 1.0)])
        assert 0.0 <= info2["p_in"] <= 1.0 and info2["score"] >= info["p_in"] - 1e-9
