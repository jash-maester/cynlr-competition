"""Bayes hedge at path junctions (plans/10-critical-review.md B8, plans/03 "Junction handling").

Right after a junction the green's future is multimodal: the new path starts at (about) the previous end point
and heads for three uniformly random seeds (re/SPEC.md §2).  :func:`mc_first_points` draws that prior exactly
as the app does — 3 uniform seeds in the inset rectangle, 3 linear ramps of N samples, least-squares cubic
B-spline with 10 control points, rounded and clipped — for S seed triplets at once (batched normal equations),
keeping the first K drawn points relative to the start.  :class:`JunctionPosterior` holds those sample paths
together with hypotheses for the time of the path's first tick and re-weights both with every new
snapshot of the new path (a particle posterior); :func:`choose_target` picks the integer command maximising the
expected number of scored-inside ticks over the command's tick coverage (indicator/Gaussian box probabilities on
a coarse-to-fine grid, separable matmuls).  :class:`HedgeController` is the spline controller with this hedge
(``hedge="mc"``) instead of "hold at the previous end".
"""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import ndtr

from chase.classical.spline_ctrl import SplineController

__all__ = ["HedgeController", "HedgeTables", "JunctionPosterior", "choose_target", "mc_first_points"]


# ------------------------------------------------------------------------------------------ MC generator
def mc_first_points(rng: np.random.Generator, p0, n: int, pane_w: int, pane_h: int, S: int = 256, K: int = 48,
                    inset: int = 28, degree: int = 3, n_ctrl: int = 10) -> np.ndarray:
    """First ``K`` drawn green positions of ``S`` random paths from ``p0`` (int (2,)), relative to ``p0``,
    float (S, K, 2): ``[s, k]`` is the green at the (k+1)-th tick of the path.  Mirrors ``chase.sim.path``
    (centripetal parameters, clamped uniform knots, plain LS, ``fit[1:]``, the first tick drawing path index 1,
    round-half-even, clip to the inset box)."""
    p0 = np.asarray(p0, np.int32)
    span = np.array([pane_w - 2 * inset, pane_h - 2 * inset], float)
    seeds = np.empty((S, 4, 2), np.float64)
    seeds[:, 0] = p0
    seeds[:, 1:] = np.rint(rng.random((S, 3, 2)) * span + inset)
    start, end = seeds[:, :-1], seeds[:, 1:]  # (S, 3, 2)
    delta = (end - start) / (n - 1)
    k = np.arange(n, dtype=np.float64)
    ramp = (start[:, :, None, :] + k[None, None, :, None] * delta[:, :, None, :]).reshape(S, 3 * n, 2)
    d = np.sqrt(np.sqrt(np.sum(np.diff(ramp, axis=1) ** 2, axis=2)))  # centripetal increments (S, 3n-1)
    u = np.zeros((S, 3 * n))
    np.cumsum(d, axis=1, out=u[:, 1:])
    tot = u[:, -1:].copy()
    tot[tot <= 0] = 1.0
    u /= tot
    u[:, -1] = 1.0
    n_int = n_ctrl - degree - 1
    t = np.concatenate([np.zeros(degree + 1), np.linspace(0.0, 1.0, n_int + 2)[1:-1], np.ones(degree + 1)])
    A = BSpline.design_matrix(u.ravel(), t, degree).toarray().reshape(S, 3 * n, n_ctrl)
    ata = np.matmul(A.transpose(0, 2, 1), A)
    atp = np.matmul(A.transpose(0, 2, 1), ramp)
    try:
        c = np.linalg.solve(ata, atp)
    except np.linalg.LinAlgError:
        c = np.linalg.solve(ata + 1e-9 * np.eye(n_ctrl)[None], atp)
    kk = min(K + 2, 3 * n)
    fit = np.matmul(A[:, :kk], c)  # (S, K+2, 2); path = fit[1:], and the first tick draws path[1] = fit[2]
    pts = np.rint(fit[:, 2:])
    lo = np.array([inset, inset], float)
    hi = np.array([pane_w - inset, pane_h - inset], float)
    pts = np.minimum(np.maximum(pts, lo), hi)
    return pts - p0[None, None, :].astype(float)


class HedgeTables:
    """Cache of :func:`mc_first_points` tables keyed by (N, quantised p0, pane)."""

    def __init__(self, S: int = 256, K: int = 48, quant_px: int = 24, seed: int = 0, inset: int = 28) -> None:
        self.S, self.K, self.q, self.inset = int(S), int(K), int(quant_px), int(inset)
        self.rng = np.random.default_rng(seed)
        self.cache: dict[tuple, np.ndarray] = {}
        self.n_built = 0
        self.build_ms = 0.0

    def get(self, n: int, p0, pane_w: int, pane_h: int) -> np.ndarray:
        import time

        p0 = np.asarray(p0, np.int64)
        key = (int(n), int(p0[0]) // self.q, int(p0[1]) // self.q, int(pane_w), int(pane_h))
        tab = self.cache.get(key)
        if tab is None:
            t0 = time.perf_counter()
            pq = np.array([key[1] * self.q + self.q // 2, key[2] * self.q + self.q // 2], np.int32)
            if np.array_equal(p0, [0, 0]):
                pq = p0.astype(np.int32)  # the very first path starts exactly at (0, 0)
            tab = mc_first_points(self.rng, pq, int(n), int(pane_w), int(pane_h), self.S, self.K, self.inset)
            if len(self.cache) > 64:
                self.cache.clear()
            self.cache[key] = tab
            self.n_built += 1
            self.build_ms += (time.perf_counter() - t0) * 1e3
        return tab


# ------------------------------------------------------------------------------------------ posterior
class JunctionPosterior:
    """Particles = (first-tick-time hypothesis h, MC path s) with weights; ``condition(x, g)`` multiplies in the
    likelihood of a snapshot of the new path drawn at curve time ``x``; ``points(x)`` returns the weighted green
    positions at curve time ``x`` (the previous end point while x < h, MC path point ``round((x − h)/T)``
    afterwards).  ``rel`` may be None ("hold" prior: the green stays at the previous end)."""

    def __init__(self, hyps, prior, p0, rel: np.ndarray | None, tick_ms: float, cond_sigma_px: float = 3.0,
                 cond_frac: float = 0.15) -> None:
        self.hyps = np.asarray(hyps, float)
        self.p0 = np.asarray(p0, float)
        self.rel = rel
        self.T = float(tick_ms)
        self.S = 1 if rel is None else rel.shape[0]
        self.K = 0 if rel is None else rel.shape[1]
        self.logw = np.log(np.asarray(prior, float) / np.sum(prior))[:, None] * np.ones((1, self.S))
        self.sigma0 = float(cond_sigma_px)
        self.frac = float(cond_frac)
        self.spread = None if rel is None else np.median(np.abs(rel), axis=(0, 2))  # (K,)
        self.n_cond = 0

    def _k(self, x: float) -> np.ndarray:
        return np.rint((float(x) - self.hyps) / self.T).astype(int)  # (H,)

    def _sigma(self, k: int) -> float:
        if self.spread is None:
            return self.sigma0
        return max(self.sigma0, self.frac * float(self.spread[min(k, self.K - 1)]))

    def condition(self, x: float, g) -> None:
        g = np.asarray(g, float)
        for i, ki in enumerate(self._k(x)):
            if ki < 0:
                pred = self.p0[None, :]
                sig = self.sigma0
            elif self.rel is None:
                pred = self.p0[None, :]
                sig = self.sigma0 * 4.0
            else:
                pred = self.p0[None, :] + self.rel[:, min(ki, self.K - 1)]
                sig = self._sigma(ki) * (1.0 if ki < self.K else 3.0)
            r2 = np.sum((g[None, :] - pred) ** 2, axis=1)
            self.logw[i] -= r2 / (2.0 * sig * sig)
        self.logw -= self.logw.max()
        self.n_cond += 1

    @property
    def weights(self) -> np.ndarray:
        w = np.exp(self.logw)
        return w / w.sum()

    def h_posterior(self) -> np.ndarray:
        return self.weights.sum(axis=1)

    @property
    def h_mode(self) -> float:
        return float(self.hyps[int(np.argmax(self.h_posterior()))])

    def points(self, x: float) -> tuple[np.ndarray, np.ndarray]:
        """Weighted green positions (Q, 2), (Q,) at curve time ``x``."""
        w = self.weights
        pts = np.empty((len(self.hyps), self.S, 2))
        for i, ki in enumerate(self._k(x)):
            if ki < 0 or self.rel is None:
                pts[i] = self.p0[None, :]
            else:
                pts[i] = self.p0[None, :] + self.rel[:, min(ki, self.K - 1)]
        return pts.reshape(-1, 2), w.reshape(-1)


# ------------------------------------------------------------------------------------------ target choice
def _score_grid(cx: np.ndarray, cy: np.ndarray, half: float, mc_terms, gauss_terms) -> np.ndarray:
    s = np.zeros((cx.size, cy.size))
    for p_m, pts, w in mc_terms:
        ix = (np.abs(pts[:, 0][None, :] - cx[:, None]) <= half).astype(float)  # (nx, Q)
        iy = (np.abs(pts[:, 1][None, :] - cy[:, None]) <= half).astype(float)  # (ny, Q)
        s += p_m * ((ix * w[None, :]) @ iy.T)
    for p_m, mu, sig in gauss_terms:
        px = ndtr((cx + half - mu[0]) / sig[0]) - ndtr((cx - half - mu[0]) / sig[0])
        py = ndtr((cy + half - mu[1]) / sig[1]) - ndtr((cy - half - mu[1]) / sig[1])
        s += p_m * np.outer(px, py)
    return s


def choose_target(mc_terms, gauss_terms, half: float, step: int = 4, max_grid: int = 96) -> tuple[np.ndarray, float]:
    """Integer green-space target maximising Σ_m p_m P(inside ±half at tick m).

    ``mc_terms``: list of ``(p_m, points (Q, 2), weights (Q,))``; ``gauss_terms``: list of ``(p_m, mu (2,),
    sigma (2,))``.  Coarse grid at ``step`` px over the support, then a 1-px refinement.  Returns ``(c (2,)
    int, score)``."""
    xs, ys = [], []
    for _p, pts, w in mc_terms:
        keep = w > 1e-4 * w.max()
        xs.append(pts[keep, 0])
        ys.append(pts[keep, 1])
    for _p, mu, sig in gauss_terms:
        xs.append(np.array([mu[0] - 2 * sig[0], mu[0] + 2 * sig[0]]))
        ys.append(np.array([mu[1] - 2 * sig[1], mu[1] + 2 * sig[1]]))
    ax = np.concatenate(xs)
    ay = np.concatenate(ys)
    lo = np.array([ax.min(), ay.min()]) - half
    hi = np.array([ax.max(), ay.max()]) + half
    st = max(step, math.ceil((hi - lo).max() / max_grid))
    cx = np.arange(math.floor(lo[0]), math.ceil(hi[0]) + 1, st, dtype=float)
    cy = np.arange(math.floor(lo[1]), math.ceil(hi[1]) + 1, st, dtype=float)
    s = _score_grid(cx, cy, half, mc_terms, gauss_terms)
    i, j = _argmax_centre(s)
    fx = np.arange(cx[i] - st, cx[i] + st + 1, 1.0)
    fy = np.arange(cy[j] - st, cy[j] + st + 1, 1.0)
    s2 = _score_grid(fx, fy, half, mc_terms, gauss_terms)
    i2, j2 = _argmax_centre(s2)
    return np.array([int(fx[i2]), int(fy[j2])]), float(s2[i2, j2])


def _argmax_centre(s: np.ndarray, tol: float = 1e-9) -> tuple[int, int]:
    """Index of the maximum; among ties (a box wider than the cluster) the centre of the tied cells, so the
    target keeps the largest margin on both sides."""
    m = s.max()
    ii, jj = np.nonzero(s >= m - tol)
    i = int(np.round(ii.mean()))
    j = int(np.round(jj.mean()))
    if s[i, j] < m - tol:  # a non-convex tie set: fall back to the first maximum
        k = int(np.argmax(s))
        return int(k // s.shape[1]), int(k % s.shape[1])
    return i, j


# ------------------------------------------------------------------------------------------ controller
class HedgeController(SplineController):
    """Spline controller with the Monte-Carlo Bayes hedge at junctions (registry name ``hedge``)."""

    name = "hedge"

    def __init__(self, **kw) -> None:
        kw.setdefault("hedge", "mc")
        super().__init__(**kw)
        self.name = "hedge"
