"""Particle filter over a new path's seeds (re/SPEC.md §2) conditioned on stale snapshots and fresh flags.

Prior (SPEC §2): the new path starts at the previous end point ``p0`` (seed 0) and heads for three seeds uniform
in the inset rectangle; the drawn greens are the rounded, clipped points of a least-squares cubic B-spline (10
control points, clamped uniform knots, centripetal parameters) through the 3 linear ramps of ``N`` samples.

**Fast replica.**  For the ramp the centripetal parameters depend only on the two fractions
``f_j = sqrt(L_j) / Σ sqrt(L_i)`` (j = 0, 1) of the segment lengths: inside segment j the increments are all
``sqrt(L_j/(N-1))`` and the duplicated joints add 0.  Given ``u`` the fit is linear in the 4 seeds
(``ramp = M S``, ``fit = A (AᵀA)⁻¹ AᵀM S``), so the first K drawn points are ``H(f0, f1) S`` with a
(K × 4) matrix ``H``.  :class:`SplineTable` tabulates ``H`` on a (G+1)² grid over (f0, f1) once per N and
interpolates bilinearly: a bank of 4096 particles costs a few ms instead of ~0.8 s for the exact batched
fit (``chase.classical.hedge.mc_first_points``), and matches ``chase.sim.path`` to ≲ 0.05 px before
rounding (tests/analysis).

**Filter.**  :class:`JunctionPF` holds S particles (seed triplets) with their first K drawn greens and log
weights.  Observations:

* snapshot of the new path's tick k (exact integer green): Gaussian kernel of width ``σ_k``;
* error flags (ex, ey) of tick k given the blue ``Pb`` that was scored: per axis the app flags iff
  ``|(Pg + Sg)/2 − (Pb + Sb)/2| > T`` (``chase.sim.bounds.flags``); the likelihood is that indicator smoothed
  by ``Φ(·/σ_k)`` at the integer mid-point and mixed with a lapse ``eps`` (σ = eps = 0 → the exact rule).

``σ_k = max(sigma_min, kappa · std_w(k) · ESS^(−1/6))`` (a 2-D Silverman-type bandwidth) keeps the posterior
from collapsing onto the nearest of a finite set of particles (the true seeds are never in the bank).
:meth:`JunctionPF.choose` maximises P(inside) (optionally + λ · the flag's mutual information) over integer
targets on a coarse-to-fine grid.  With the hard flag rule the flag pair is a deterministic function of the
particle, so its mutual information with the posterior (the expected entropy reduction) is the entropy of its
predictive distribution — it comes for free from the P(inside) matrix products.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import ndtr

__all__ = ["JunctionPF", "SplineTable", "centripetal_fractions", "flag_prob", "inside_limit", "make_particles",
           "sample_prior_seeds"]


# ------------------------------------------------------------------------------------------ fast replica
def _ramp_matrix(n: int) -> np.ndarray:
    """(3n × 4) weights of the seeds in NI's ramp (joints duplicated)."""
    k = np.arange(n, dtype=np.float64) / (n - 1)
    M = np.zeros((3 * n, 4))
    for j in range(3):
        M[j * n:(j + 1) * n, j] = 1.0 - k
        M[j * n:(j + 1) * n, j + 1] = k
    return M


def _params(n: int, f0: np.ndarray, f1: np.ndarray) -> np.ndarray:
    """Centripetal data parameters (B, 3n) for fractions f0, f1 (f2 = 1 − f0 − f1 ≥ 0)."""
    f0 = np.asarray(f0, float)[:, None]
    f1 = np.asarray(f1, float)[:, None]
    f2 = np.maximum(1.0 - f0 - f1, 0.0)
    k = np.arange(n, dtype=np.float64)[None, :] / (n - 1)
    u = np.concatenate([k * f0, f0 + k * f1, f0 + f1 + k * f2], axis=1)
    u = np.clip(u, 0.0, 1.0)
    u[:, -1] = 1.0
    return u


class SplineTable:
    """``H(f0, f1)`` (K × 4) such that the first K drawn greens (unrounded) are ``H @ seeds`` (see module doc).

    Row k is the green drawn at the (k+1)-th tick of the path: path index 1 + k = fit index 2 + k."""

    def __init__(self, n: int, K: int = 48, grid: int = 128, degree: int = 3, n_ctrl: int = 10,
                 chunk: int = 64) -> None:
        self.n, self.K, self.G = int(n), int(K), int(grid)
        n_int = n_ctrl - degree - 1
        t = np.concatenate([np.zeros(degree + 1), np.linspace(0.0, 1.0, n_int + 2)[1:-1], np.ones(degree + 1)])
        M = _ramp_matrix(self.n)
        g = np.linspace(0.0, 1.0, self.G + 1)
        F0, F1 = np.meshgrid(g, g, indexing="ij")
        f0 = F0.ravel()
        f1 = np.minimum(F1.ravel(), 1.0 - f0)  # continuous extension beyond the simplex
        kk = min(self.K + 2, 3 * self.n)
        H = np.zeros((f0.size, self.K, 4))
        ridge = 1e-12 * np.eye(n_ctrl)[None]
        for s in range(0, f0.size, chunk):
            u = _params(self.n, f0[s:s + chunk], f1[s:s + chunk])  # (c, 3n)
            c = u.shape[0]
            A = BSpline.design_matrix(u.ravel(), t, degree).toarray().reshape(c, 3 * self.n, n_ctrl)
            ata = np.matmul(A.transpose(0, 2, 1), A) + ridge
            atm = np.matmul(A.transpose(0, 2, 1), M)
            Gm = np.linalg.solve(ata, atm)  # (c, n_ctrl, 4)
            h = np.matmul(A[:, 2:kk], Gm)  # (c, kk-2, 4)
            H[s:s + chunk, :h.shape[1]] = h
            if h.shape[1] < self.K:  # paths shorter than K+1 points: hold the last one
                H[s:s + chunk, h.shape[1]:] = h[:, -1:]
        self.H = H.reshape(self.G + 1, self.G + 1, self.K, 4)

    def first_points(self, seeds) -> np.ndarray:
        """Unrounded first K greens (S, K, 2) for seeds (S, 4, 2)."""
        s = np.asarray(seeds, float)
        return np.einsum("skc,scd->skd", self.weights(s), s)

    def weights(self, seeds) -> np.ndarray:
        """Interpolated ``H(f0, f1)`` (S, K, 4) for seeds (S, 4, 2): ``first_points = H @ seeds``.  Column 0 is
        the weight of the start point: a shift δ of p0 moves the greens by ``H[..., 0] δ`` plus the (ignored)
        change of f0, f1 — about 15–20 % of |δ| on the first ticks."""
        s = np.asarray(seeds, float)
        f0, f1 = centripetal_fractions(s)
        x = f0 * self.G
        y = f1 * self.G
        i = np.clip(np.floor(x).astype(int), 0, self.G - 1)
        j = np.clip(np.floor(y).astype(int), 0, self.G - 1)
        a = (x - i)[:, None, None]
        b = (y - j)[:, None, None]
        H = self.H
        return ((1 - a) * (1 - b) * H[i, j] + a * (1 - b) * H[i + 1, j] + (1 - a) * b * H[i, j + 1]
                + a * b * H[i + 1, j + 1])  # (S, K, 4)


def centripetal_fractions(seeds) -> tuple[np.ndarray, np.ndarray]:
    """(f0, f1) = sqrt(L_j)/Σ sqrt(L_i) for seeds (S, 4, 2); equal thirds for a degenerate (all-equal) seed set."""
    s = np.asarray(seeds, float)
    L = np.sqrt(np.sum(np.diff(s, axis=1) ** 2, axis=2))  # (S, 3)
    r = np.sqrt(L)
    tot = r.sum(axis=1)
    bad = tot <= 0
    tot[bad] = 1.0
    f = r / tot[:, None]
    f[bad] = 1.0 / 3.0
    return f[:, 0], f[:, 1]


def sample_prior_seeds(rng: np.random.Generator, p0, S: int, pane_w: int, pane_h: int, inset: int = 28) -> np.ndarray:
    """(S, 4, 2) float seeds: [p0] + 3 × round_half_even(U[inset, pane − inset)) (``path.sample_seeds``)."""
    span = np.array([pane_w - 2 * inset, pane_h - 2 * inset], float)
    seeds = np.empty((S, 4, 2))
    seeds[:, 0] = np.asarray(p0, float)
    seeds[:, 1:] = np.rint(rng.random((S, 3, 2)) * span + inset)
    return seeds


def make_particles(rng: np.random.Generator, p0, table: SplineTable, S: int, pane_w: int, pane_h: int,
                   inset: int = 28) -> tuple[np.ndarray, np.ndarray]:
    """Prior particles: (seeds (S, 4, 2) float, drawn greens (S, K, 2) int32, rounded and clipped like the app)."""
    seeds = sample_prior_seeds(rng, p0, S, pane_w, pane_h, inset)
    pts = np.rint(table.first_points(seeds))
    lo = np.array([inset, inset], float)
    hi = np.array([pane_w - inset, pane_h - inset], float)
    pts = np.minimum(np.maximum(pts, lo), hi).astype(np.int32)
    return seeds, pts


# ------------------------------------------------------------------------------------------ flag model
def inside_limit(T: float, strict: bool = True) -> int:
    """Largest integer |Pg − c| that is NOT flagged, with c = Pb − (Sg − Sb) the green-space target.

    Flag iff ``|(Pg + Sg)/2 − (Pb + Sb)/2| > T`` ⇔ ``|Pg − c| > 2T`` (strict) or ``≥ 2T`` (non-strict)."""
    two_t = 2.0 * float(T)
    return math.floor(two_t) if strict else math.ceil(two_t) - 1


def flag_prob(pg, pb, sg, sb, T, strict: bool = True, sigma: float = 0.0, eps: float = 0.0):
    """P(ex = 1), P(ey = 1) for greens ``pg`` (..., 2) and blue ``pb`` (2,) or (..., 2).

    sigma = 0, eps = 0 reproduces ``chase.sim.bounds.flags`` exactly (0/1).  sigma > 0 smooths the indicator
    at the integer mid-point ``lim + 0.5`` (``lim`` = :func:`inside_limit`); eps mixes in a lapse (a flag bit
    that is random with probability eps)."""
    pg = np.asarray(pg, float)
    pb = np.asarray(pb, float)
    d = np.abs(pg - (pb - (float(sg) - float(sb))))  # |Pg − c|
    lim = inside_limit(T, strict)
    if sigma <= 0.0:
        p = (d > lim + 0.5).astype(float)
    else:
        p = ndtr((d - (lim + 0.5)) / float(sigma))
    if eps > 0.0:
        p = 0.5 * eps + (1.0 - eps) * p
    return p[..., 0], p[..., 1]


# ------------------------------------------------------------------------------------------ filter
class JunctionPF:
    """Particle posterior over a new path (see the module docstring).

    ``pts`` (S, K, 2) int drawn greens per particle; ``sg``/``sb``/``T``/``strict`` the scoring constants;
    ``cmd_lo``/``cmd_hi`` the blue clamp box (a target is only chosen where the blue is not clamped)."""

    def __init__(self, pts: np.ndarray, sg: int, T: float, strict: bool = True, sb: int = 20,
                 seeds: np.ndarray | None = None, kappa: float = 1.0, sigma_min: float = 1.0, eps: float = 0.01,
                 cmd_lo=(28, 28), cmd_hi=(1492, 1142), prune: float = 1e-5, max_q: int = 1024) -> None:
        self.pts = np.asarray(pts, np.int32)
        self.S, self.K = self.pts.shape[:2]
        self.ptsf = self.pts.astype(np.float64)
        self.seeds = seeds
        self.sg, self.sb, self.T, self.strict = int(sg), int(sb), float(T), bool(strict)
        self.off = self.sg - self.sb
        self.lim = inside_limit(self.T, self.strict)
        self.kappa, self.sigma_min, self.eps = float(kappa), float(sigma_min), float(eps)
        self.c_lo = np.asarray(cmd_lo, float) - self.off  # green-space target range with an unclamped blue
        self.c_hi = np.asarray(cmd_hi, float) - self.off
        self.prune, self.max_q = float(prune), int(max_q)
        self.logw = np.zeros(self.S)
        self.n_snap = 0
        self.n_flag = 0
        self.seen_snap: set[int] = set()
        self.seen_flag: set[int] = set()

    # -- weights -------------------------------------------------------------------------------------------
    @property
    def logw(self) -> np.ndarray:
        return self._logw

    @logw.setter
    def logw(self, v: np.ndarray) -> None:
        self._logw = v
        self._w = None

    @property
    def w(self) -> np.ndarray:
        """Normalised weights (cached until the next update)."""
        if self._w is None:
            w = np.exp(self._logw - self._logw.max())
            self._w = w / w.sum()
        return self._w

    def ess(self) -> float:
        w = self.w
        return float(1.0 / np.sum(w * w))

    def _kc(self, k: int) -> int:
        return int(min(max(k, 0), self.K - 1))

    def moments(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Weighted mean (2,) and std (2,) of the green at tick k."""
        w = self.w
        p = self.ptsf[:, self._kc(k)]
        m = w @ p
        v = w @ (p - m) ** 2
        return m, np.sqrt(np.maximum(v, 0.0))

    def sigma(self, k: int) -> float:
        _m, sd = self.moments(k)
        return max(self.sigma_min, self.kappa * float(sd.mean()) * self.ess() ** (-1.0 / 6.0))

    def entropy(self) -> float:
        """Shannon entropy (bits) of the particle weights (log2 S for the prior)."""
        w = self.w
        w = w[w > 0]
        return float(-(w * np.log2(w)).sum())

    # -- observations --------------------------------------------------------------------------------------
    def condition_snapshot(self, k: int, g) -> None:
        """A snapshot showing green ``g`` drawn at tick k of this path."""
        if k < 0 or k >= self.K or k in self.seen_snap:
            return
        s = self.sigma(k)
        r2 = np.sum((self.ptsf[:, k] - np.asarray(g, float)) ** 2, axis=1)
        lw = self.logw - r2 / (2.0 * s * s)
        self.logw = lw - lw.max()
        self.seen_snap.add(int(k))
        self.n_snap += 1

    def flag_lik(self, k: int, blue, sigma: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Per-particle P(ex = 1), P(ey = 1) at tick k for the scored blue."""
        s = self.sigma(k) if sigma is None else sigma
        return flag_prob(self.ptsf[:, self._kc(k)], blue, self.sg, self.sb, self.T, self.strict, s, self.eps)

    def condition_flags(self, k: int, blue, ex: bool, ey: bool) -> None:
        """Error flags (ex, ey) of tick k with the scored blue top-left ``blue``."""
        if k < 0 or k >= self.K or k in self.seen_flag:
            return
        px, py = self.flag_lik(k, blue)
        lx = px if ex else 1.0 - px
        ly = py if ey else 1.0 - py
        lw = self.logw + np.log(np.maximum(lx, 1e-300)) + np.log(np.maximum(ly, 1e-300))
        self.logw = lw - lw.max()
        self.seen_flag.add(int(k))
        self.n_flag += 1

    # -- decisions -----------------------------------------------------------------------------------------
    def _support(self, rng_u: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
        """(indices, weights) used for a decision: the particles above ``prune`` × max weight, systematically
        resampled to at most ``max_q`` distinct draws (duplicates merged) when there are more."""
        w = self.w
        keep = np.flatnonzero(w > self.prune * w.max())
        wk = w[keep] / w[keep].sum()
        if keep.size > self.max_q:
            pos = (np.arange(self.max_q) + rng_u) / self.max_q
            j = np.minimum(np.searchsorted(np.cumsum(wk), pos), keep.size - 1)
            u, cnt = np.unique(j, return_counts=True)
            keep, wk = keep[u], cnt / float(self.max_q)
        return keep, wk

    def _scores(self, cx, cy, X, Y, Wq, lam: float, J: int) -> np.ndarray:
        """P(inside) (+ λ · H(flag pair) in bits) on the grid cx × cy.  With the hard flag rule the flag pair
        is a deterministic function of the particle, so its mutual information with the particle is the entropy
        of its predictive distribution: q00 = P(inside) of the first tick, q0· / q·0 its per-axis marginals."""
        ix = (np.abs(X[:, None] - cx[None, :]) <= self.lim).astype(np.float32)  # (Q·J, nx)
        iy = (np.abs(Y[:, None] - cy[None, :]) <= self.lim).astype(np.float32)
        wx = ix * Wq[:, None].astype(np.float32)
        s = (wx.T @ iy).astype(np.float64)  # P(inside) (nx, ny)
        if lam > 0.0:
            w0 = Wq[::J] * J  # first tick only (particle-major layout); weights of that tick sum to 1
            ix0, iy0, wx0 = ix[::J], iy[::J], wx[::J] * J
            q00 = (wx0.T @ iy0).astype(np.float64)
            qx0 = (w0 @ ix0).astype(np.float64)  # P(ex = 0)
            qy0 = (w0 @ iy0).astype(np.float64)
            q01 = np.maximum(qx0[:, None] - q00, 0.0)
            q10 = np.maximum(qy0[None, :] - q00, 0.0)
            q11 = np.maximum(1.0 - q00 - q01 - q10, 0.0)
            H = np.zeros_like(q00)
            for q in (q00, q01, q10, q11):
                H -= q * np.log2(np.clip(q, 1e-12, 1.0))
            s = s + lam * H
        return s

    def choose(self, ticks, lam: float = 0.0) -> tuple[np.ndarray, dict]:
        """Integer green-space target c maximising Σ_j ω_j P(inside at tick k_j) (+ λ · the mutual information,
        in bits, between the first tick's flag pair and the particle).  ``ticks`` = [(k, ω), ...].
        The blue to send is ``c + Sg − Sb``."""
        keep, w = self._support()
        ks = [self._kc(k) for k, _ in ticks]
        J = len(ks)
        om = np.asarray([o for _, o in ticks], float)
        om = om / om.sum()
        X = self.ptsf[keep][:, ks, 0].ravel()  # (Q·J,) particle-major
        Y = self.ptsf[keep][:, ks, 1].ravel()
        Wq = (w[:, None] * om[None, :]).ravel()
        lo = np.array([X.min(), Y.min()]) - self.lim
        hi = np.array([X.max(), Y.max()]) + self.lim
        lo = np.clip(lo, self.c_lo, self.c_hi)
        hi = np.clip(hi, self.c_lo, self.c_hi)
        span = float((hi - lo).max())
        st = max(1, math.ceil(span / 40.0))
        cx = np.arange(math.floor(lo[0]), math.ceil(hi[0]) + 1, st, dtype=float)
        cy = np.arange(math.floor(lo[1]), math.ceil(hi[1]) + 1, st, dtype=float)
        s = self._scores(cx, cy, X, Y, Wq, lam, J)
        i, j = _argmax_centre(s)
        if st > 1:
            fx = np.unique(np.clip(np.arange(cx[i] - st + 1, cx[i] + st), self.c_lo[0], self.c_hi[0]))
            fy = np.unique(np.clip(np.arange(cy[j] - st + 1, cy[j] + st), self.c_lo[1], self.c_hi[1]))
            s2 = self._scores(fx, fy, X, Y, Wq, lam, J)
            i2, j2 = _argmax_centre(s2)
            c = np.array([fx[i2], fy[j2]])
            score = float(s2[i2, j2])
        else:
            c = np.array([cx[i], cy[j]])
            score = float(s[i, j])
        c = np.rint(c).astype(np.int64)
        ix = (np.abs(X - c[0]) <= self.lim) & (np.abs(Y - c[1]) <= self.lim)
        p_in = float(Wq @ ix)
        return c, {"p_in": p_in, "score": score, "q": int(keep.size), "step": st}

    def choose_voi(self, ticks, lookahead: int = 2, gamma: float = 1.0, mags=(0.25, 0.5, 0.75),
                   max_q: int = 256, grid_f: int = 10) -> tuple[np.ndarray, dict]:
        """One-step value-of-information lookahead.  Candidates = the greedy target c* and c* shifted along
        ±x, ±y (``mags`` × the half box) and the four diagonals at the middle magnitude.  For each candidate

            score(c) = P(inside at k | c) + γ · Σ_o max_c' Σ_q w_q P(o | q, c) 1[inside at k + L | q, c']

        i.e. P(inside now) plus the expected best P(inside) at the tick where the flag pair o of this tick is
        first usable (``lookahead`` L ticks later), after the Bayes update on o (hard flag rule, softened by
        σ_k).  γ weights the future tick (≈ how many later ticks the information keeps paying off)."""
        c_star, info = self.choose(ticks)
        keep, w = self._support()
        if keep.size > max_q:
            keep, w = keep[np.argsort(w)[-max_q:]], np.sort(w)[-max_q:]
            w = w / w.sum()
        k0 = self._kc(ticks[0][0])
        kf = self._kc(k0 + int(lookahead))
        L = float(self.lim)
        offs = [(0.0, 0.0)]
        for m in mags:
            offs += [(m * L, 0.0), (-m * L, 0.0), (0.0, m * L), (0.0, -m * L)]
        mm = mags[len(mags) // 2] * L
        offs += [(mm, mm), (mm, -mm), (-mm, mm), (-mm, -mm)]
        C = np.clip(np.rint(c_star[None, :] + np.asarray(offs)), self.c_lo, self.c_hi)  # (C, 2)
        P0 = self.ptsf[keep, k0]  # (Q, 2)
        Pf = self.ptsf[keep, kf]
        d = np.abs(P0[None, :, :] - C[:, None, :])  # (C, Q, 2)
        now = ((d[..., 0] <= L) & (d[..., 1] <= L)).astype(np.float64) @ w  # (C,)
        sig = self.sigma(k0)
        pf = ndtr((d - (L + 0.5)) / sig)
        pf = 0.5 * self.eps + (1 - self.eps) * pf  # P(flag = 1 | particle, c) per axis
        px, py = pf[..., 0], pf[..., 1]
        lik = np.stack([(1 - px) * (1 - py), (1 - px) * py, px * (1 - py), px * py])  # (4, C, Q)
        A = (lik * w[None, None, :]).reshape(-1, keep.size).astype(np.float32)  # (4C, Q)
        lo = Pf.min(axis=0) - L
        hi = Pf.max(axis=0) + L
        st = max(1.0, float((hi - lo).max()) / grid_f)
        gx = np.arange(lo[0], hi[0] + st, st)
        gy = np.arange(lo[1], hi[1] + st, st)
        ixf = (np.abs(Pf[:, 0:1] - gx[None, :]) <= L).astype(np.float32)  # (Q, nx)
        iyf = (np.abs(Pf[:, 1:2] - gy[None, :]) <= L).astype(np.float32)  # (Q, ny)
        V = np.matmul((A[:, :, None] * ixf[None]).transpose(0, 2, 1), iyf)  # (4C, nx, ny)
        best = V.reshape(4, C.shape[0], -1).max(axis=2).sum(axis=0)  # (C,)
        score = now + gamma * best
        i = int(np.argmax(score))
        c = C[i].astype(np.int64)
        info = {"p_in": self.p_inside_multi(ticks, c), "score": float(score[i]), "voi": float(best[i]),
                "shift": float(np.hypot(*(C[i] - c_star))), "q": int(keep.size), "step": st}
        return c, info

    def p_inside_multi(self, ticks, c) -> float:
        om = np.asarray([o for _, o in ticks], float)
        om = om / om.sum()
        return float(sum(o * self.p_inside(k, c) for (k, _), o in zip(ticks, om)))

    def p_inside(self, k: int, c) -> float:
        """Posterior P(inside at tick k) for green-space target c."""
        p = self.ptsf[:, self._kc(k)]
        ok = (np.abs(p[:, 0] - c[0]) <= self.lim) & (np.abs(p[:, 1] - c[1]) <= self.lim)
        return float(self.w @ ok)


def _argmax_centre(s: np.ndarray, tol: float = 1e-9) -> tuple[int, int]:
    """Index of the maximum; among ties the centre of the tied cells (keeps the largest margin)."""
    m = s.max()
    ii, jj = np.nonzero(s >= m - tol)
    i = int(np.round(ii.mean()))
    j = int(np.round(jj.mean()))
    if s[i, j] < m - tol:
        k = int(np.argmax(s))
        return int(k // s.shape[1]), int(k % s.shape[1])
    return i, j
