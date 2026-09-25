"""Metrics for the unified evaluation harness (plans/06-evaluation.md).

The primary metric is the app's own **Error % per path** (flagged UI ticks / ticks since the path start,
from the twin's counters).  Per cell a method is summarised by the mean, the p95 and the **pass rate**
(share of paths with Error % < 1 %) with a percentile-bootstrap 95 % CI over paths
(:func:`chase.classical.eval_grid.bootstrap_ci`, reused).

Because every method in a cell sees the same paths (common random numbers: the twin is seeded identically,
see :mod:`chase.eval.harness`), two methods are compared with a **paired** bootstrap: path indices are
resampled jointly and the difference in pass rate / mean Error % is recomputed on each resample
(:func:`paired_bootstrap_diff`).  Several training seeds of one configuration are summarised as
mean ± std across seeds (:func:`seed_group`).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from chase.classical.eval_grid import bootstrap_ci

__all__ = ["PASS_THRESHOLD", "bootstrap_ci", "paired_bootstrap_diff", "seed_group", "summarize"]

PASS_THRESHOLD = 1.0  # Error % below which a path passes (plans/06)


def summarize(errors, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """mean / p95 / pass rate with a bootstrap 95 % CI of the pass rate (NaN for an empty list)."""
    e = np.asarray(errors, float)
    nan = float("nan")
    if e.size == 0:
        return {"n": 0, "mean": nan, "p95": nan, "pass_rate": nan, "ci_lo": nan, "ci_hi": nan}
    passed = (e < PASS_THRESHOLD).astype(float)
    lo, hi = bootstrap_ci(passed, n_boot=n_boot, seed=seed)
    return {"n": int(e.size), "mean": float(e.mean()), "p95": float(np.percentile(e, 95)),
            "pass_rate": float(passed.mean()), "ci_lo": lo, "ci_hi": hi}


def paired_bootstrap_diff(baseline, other, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict[str, Any]:
    """Paired bootstrap of ``other - baseline`` on per-path Error % (same path index = same path).

    Returns the observed differences ``d_mean`` (percentage points of Error %) and ``d_pass`` (pass-rate
    difference, fraction) with percentile ``(1 - alpha)`` CIs, the number of paired paths ``n`` and the share of
    paths on which ``other`` is strictly better (``win_rate``).  Lists of unequal length are truncated to the
    common prefix (paths are generated in order, so prefixes pair).  NaNs for fewer than 2 pairs.
    """
    a = np.asarray(baseline, float)
    b = np.asarray(other, float)
    n = int(min(a.size, b.size))
    nan = float("nan")
    out: dict[str, Any] = {"n": n, "d_mean": nan, "d_mean_ci": [nan, nan], "d_pass": nan,
                           "d_pass_ci": [nan, nan], "win_rate": nan}
    if n < 2:
        return out
    a, b = a[:n], b[:n]
    pa, pb = (a < PASS_THRESHOLD).astype(float), (b < PASS_THRESHOLD).astype(float)
    out["d_mean"] = float(b.mean() - a.mean())
    out["d_pass"] = float(pb.mean() - pa.mean())
    out["win_rate"] = float(np.mean(b < a))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    dm = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    dp = pb[idx].mean(axis=1) - pa[idx].mean(axis=1)
    q = (100 * alpha / 2, 100 * (1 - alpha / 2))
    out["d_mean_ci"] = [float(v) for v in np.percentile(dm, q)]
    out["d_pass_ci"] = [float(v) for v in np.percentile(dp, q)]
    return out


def seed_group(means, pass_rates, p95s=None) -> dict[str, float]:
    """Mean ± std (population std, ddof = 0) across training seeds of per-seed cell statistics."""
    m = np.asarray(means, float)
    p = np.asarray(pass_rates, float)
    out = {"k": int(m.size), "mean": float(np.nanmean(m)) if m.size else float("nan"),
           "mean_std": float(np.nanstd(m)) if m.size else float("nan"),
           "pass_rate": float(np.nanmean(p)) if p.size else float("nan"),
           "pass_std": float(np.nanstd(p)) if p.size else float("nan")}
    if p95s is not None:
        q = np.asarray(p95s, float)
        out["p95"] = float(np.nanmean(q)) if q.size else float("nan")
    return out
