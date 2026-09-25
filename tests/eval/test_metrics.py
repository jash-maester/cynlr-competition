"""Paired bootstrap and summaries on synthetic per-path errors."""
from __future__ import annotations

import numpy as np

from chase.eval.metrics import paired_bootstrap_diff, seed_group, summarize


def test_summarize_pass_rate_and_ci() -> None:
    e = np.array([0.0, 0.5, 0.99, 1.0, 2.0, 5.0])
    s = summarize(e, n_boot=500)
    assert s["n"] == 6 and s["pass_rate"] == 0.5 and abs(s["mean"] - e.mean()) < 1e-12
    assert 0.0 <= s["ci_lo"] <= 0.5 <= s["ci_hi"] <= 1.0
    assert np.isnan(summarize([])["mean"])


def test_paired_bootstrap_detects_a_consistent_improvement_that_an_unpaired_view_would_miss() -> None:
    rng = np.random.default_rng(0)
    n = 60
    base = rng.uniform(0.0, 6.0, n)          # large between-path spread ...
    other = base - 0.3 + rng.normal(0, 0.05, n)  # ... but a small, consistent improvement per path
    d = paired_bootstrap_diff(base, other, n_boot=1000, seed=1)
    assert d["n"] == n
    assert abs(d["d_mean"] - (other.mean() - base.mean())) < 1e-12
    lo, hi = d["d_mean_ci"]
    assert lo < hi < 0.0, (lo, hi)                 # the paired CI excludes zero
    assert d["win_rate"] > 0.95
    # pass-rate difference and its CI are in [-1, 1] and contain the observed value
    assert -1.0 <= d["d_pass_ci"][0] <= d["d_pass"] <= d["d_pass_ci"][1] <= 1.0


def test_paired_bootstrap_of_identical_lists_is_exactly_zero_and_short_lists_are_nan() -> None:
    e = [0.2, 1.5, 3.0, 0.0]
    d = paired_bootstrap_diff(e, e, n_boot=200)
    assert d["d_mean"] == 0.0 and d["d_pass"] == 0.0 and d["d_mean_ci"] == [0.0, 0.0]
    assert np.isnan(paired_bootstrap_diff([1.0], [2.0])["d_mean"])
    # unequal lengths pair on the common prefix
    assert paired_bootstrap_diff([1.0, 2.0, 3.0], [1.0, 2.0])["n"] == 2


def test_seed_group_mean_and_std() -> None:
    s = seed_group([1.0, 2.0, 3.0], [0.1, 0.2, 0.3], p95s=[4.0, 5.0, 6.0])
    assert s["k"] == 3 and s["mean"] == 2.0 and abs(s["mean_std"] - np.std([1, 2, 3])) < 1e-12
    assert abs(s["pass_rate"] - 0.2) < 1e-12 and s["p95"] == 5.0
