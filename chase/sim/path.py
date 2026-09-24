"""Path generation of the Chase-the-Dot app — replica of `graph_compute` (re/SPEC.md §2, re/traces/L2.md §2).

Pipeline (per new path):

    seeds = [last_pos] + 3 × U[inset, W-inset) × U[inset, H-inset)      -> (4, 2) int32   (LabVIEW round-half-even)
    ramp  = concat_i RampPatternBySamples(n, seeds[i] -> seeds[i+1])     -> (3n, 2) float64 (joints duplicated)
    fit   = 1D B-Spline Fit(ramp, degree=3, centripetal, 10 ctrl pts)    -> (3n, 2) float64 (evaluated at the data params)
    path  = fit[1:]                                                      -> (3n-1, 2) float64

What is confirmed from the extracted VIs (see NOTES_path.md for the evidence and confidence tags):
  * `1D B-Spline Fit.vi` ring "parameter selection" = (0 "equally spaced", 1 "chord length", 2 "centripetal");
    its default data: degree 3, # of control points 10, parameter selection 2. The app wires degree=3 and
    selection=2 and leaves the control-point count unwired -> 10.
  * The wrapper stacks (X, Y) into a 2-column array and calls `B-Spline Fit_nD.vi` with an EMPTY `parameter`
    array, so the parameters are computed inside the nD core from the chosen method.  The nD core is a call
    into `lvanlys.dll` (`BSplineFit_head`) — its knot placement is NOT readable from G code; we use a clamped
    uniform knot vector by default and expose the Piegl–Tiller averaging alternative (`knots="average"`).
  * Outputs "Best B-Spline Fit X/Y" have the same length as the inputs: the least-squares curve evaluated at
    the data parameters (this is what makes `fit[1:]` have 3n-1 points).

Everything is float64/NumPy; `generate_path` is per-env (paths differ in length) and takes ~1 ms for n=500.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

# NI "parameter selection" ring of 1D B-Spline Fit.vi, in ring order (0, 1, 2).
PARAM_METHODS = ("uniform", "chord", "centripetal")
NI_PARAM_RING = {0: "uniform", 1: "chord", 2: "centripetal"}
KNOT_METHODS = ("uniform", "average")


def _val(x):
    """configs/spec.yaml entries are `{value, tag, ...}` dicts; accept either the dict or a bare value."""
    return x["value"] if isinstance(x, dict) else x


@dataclass(frozen=True)
class PathParams:
    pane_w: int
    pane_h: int
    inset: int = 28
    degree: int = 3
    n_ctrl: int = 10
    param: str = "centripetal"
    knots: str = "uniform"  # 🟡 NI's knot placement is unknown; "average" = Piegl–Tiller (9.69)
    fix_ends: bool = False  # ❓ pin the end control points to the first/last data point (Piegl–Tiller A9.7)?

    def __post_init__(self):
        if self.param not in PARAM_METHODS:
            raise ValueError(f"param must be one of {PARAM_METHODS}, got {self.param!r}")
        if self.knots not in KNOT_METHODS:
            raise ValueError(f"knots must be one of {KNOT_METHODS}, got {self.knots!r}")
        if self.n_ctrl <= self.degree:
            raise ValueError("n_ctrl must exceed degree")
        if self.pane_w <= 2 * self.inset or self.pane_h <= 2 * self.inset:
            raise ValueError("pane smaller than twice the inset")

    @property
    def seed_range(self) -> tuple[int, int]:
        """(W, H) of the seed rectangle = pane size minus 2*inset (SPEC §1 `Bounds`)."""
        return self.pane_w - 2 * self.inset, self.pane_h - 2 * self.inset

    @classmethod
    def from_spec(cls, spec: dict, pane_w: int | None = None, pane_h: int | None = None, **over) -> PathParams:
        """Build from the configs/spec.yaml dict (`geometry` and `path` sections)."""
        g, p = spec["geometry"], spec["path"]
        kw = {
            "pane_w": int(pane_w if pane_w is not None else _val(g["pane_w"])),
            "pane_h": int(pane_h if pane_h is not None else _val(g["pane_h"])),
            "inset": int(_val(p["seed_inset"])),
            "degree": int(_val(p["spline_degree"])),
            "n_ctrl": int(_val(p["spline_n_ctrl"])),
            "param": str(_val(p["spline_param"])),
        }
        kw.update(over)
        return cls(**kw)


# --------------------------------------------------------------------------------------- LabVIEW primitives
def round_half_even(a) -> np.ndarray:
    """LabVIEW DBL -> I32 coercion: round to nearest, ties to even (np.rint), then int32."""
    return np.rint(np.asarray(a, dtype=np.float64)).astype(np.int32)


def clip_to_box(pos, box) -> np.ndarray:
    """NI `In Range and Coerce` on (x, y): coerce into [L, R] × [T, B].

    NI: "The function always coerces x to the exact values of upper limit or lower limit, regardless of whether
    you select Include upper limit or Include lower limit" — the include flags only affect the `In Range?`
    boolean, which the app does not wire.  So a value ≥ R coerces to exactly R (not R-1).  Float input is
    rounded half-even first (the app coerces the DBL and then converts to I32; with integer limits the two
    orders agree).
    """
    p = np.asarray(pos)
    if np.issubdtype(p.dtype, np.floating):
        p = round_half_even(p)
    left, top, right, bottom = (int(v) for v in box)
    lo = np.array([left, top], dtype=np.int32)
    hi = np.array([right, bottom], dtype=np.int32)
    return np.clip(p, lo, hi).astype(np.int32)


def load_seed_file(path) -> np.ndarray:
    """Read a saved seed file (`data/aaa`, `data/bbb`): big-endian i32 count, then i32 (x, y) pairs."""
    b = Path(path).read_bytes()
    if len(b) < 4:
        raise ValueError(f"{path}: too short for a seed file")
    k = int.from_bytes(b[:4], "big", signed=True)
    if k < 0 or len(b) != 4 + 8 * k:
        raise ValueError(f"{path}: count {k} does not match {len(b)} bytes")
    return np.frombuffer(b, dtype=">i4", count=2 * k, offset=4).reshape(k, 2).astype(np.int32)


# --------------------------------------------------------------------------------------- graph_compute stages
def sample_seeds(rng: np.random.Generator, last_pos, p: PathParams) -> np.ndarray:
    """[last_pos] + 3 points uniform in [inset, W-inset) × [inset, H-inset), rounded half-even to int32.

    App: `Ball_Bounds.L + rand()*Bounds.W` with Ball_Bounds.L = inset and Bounds.W = pane_w - 2*inset.
    """
    u = rng.random((3, 2))
    span = np.asarray(p.seed_range, dtype=np.float64)
    seeds = np.empty((4, 2), dtype=np.int32)
    seeds[0] = np.asarray(last_pos, dtype=np.int32)
    seeds[1:] = round_half_even(u * span + p.inset)
    return seeds


def ramp_polyline(seeds, n: int) -> np.ndarray:
    """NI `Ramp Pattern by Samples` per segment: x_k = start + k*(end-start)/(n-1), k = 0..n-1 (both ends
    included), the 3 segments concatenated -> (3n, 2) float64 with the joint points duplicated."""
    s = np.asarray(seeds, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != 2 or len(s) < 2:
        raise ValueError("seeds must be (k>=2, 2)")
    if n < 1:
        raise ValueError("n must be >= 1")
    start, end = s[:-1], s[1:]  # (S, 2)
    if n == 1:
        return start.copy()
    delta = (end - start) / (n - 1)
    k = np.arange(n, dtype=np.float64)
    out = start[:, None, :] + k[None, :, None] * delta[:, None, :]
    return out.reshape(-1, 2)


def parameterise(points, param: str = "centripetal") -> np.ndarray:
    """Data parameters ū_i in [0, 1] for a parametric fit.

    uniform     : ū_i = i/(M-1)                              (NI ring 0 "equally spaced")
    chord       : ū_i ∝ Σ_{j<=i} |P_j - P_{j-1}|             (NI ring 1 "chord length")
    centripetal : ū_i ∝ Σ_{j<=i} |P_j - P_{j-1}|^(1/2)        (NI ring 2 "centripetal", Lee 1989)
    Duplicate points (the ramp's joints) get equal parameters, which is harmless for a least-squares fit.
    """
    P = np.asarray(points, dtype=np.float64)
    m = len(P)
    if param == "uniform" or m < 2:
        return np.linspace(0.0, 1.0, m)
    d = np.sqrt(np.sum(np.diff(P, axis=0) ** 2, axis=1))
    if param == "centripetal":
        d = np.sqrt(d)
    elif param != "chord":
        raise ValueError(f"unknown param {param!r}")
    u = np.empty(m)
    u[0] = 0.0
    np.cumsum(d, out=u[1:])
    if u[-1] <= 0.0:  # all points identical
        return np.linspace(0.0, 1.0, m)
    u /= u[-1]
    u[-1] = 1.0
    return u


def knot_vector(u: np.ndarray, degree: int, n_ctrl: int, knots: str = "uniform") -> np.ndarray:
    """Clamped (open) knot vector with n_ctrl + degree + 1 knots on [0, 1].

    uniform : interior knots equally spaced in (0, 1)                        (default, 🟡 vs NI)
    average : Piegl & Tiller (9.68)-(9.69): d = (m+1)/(n-p+1), i = floor(j d), α = j d - i,
              u_{p+j} = (1-α) ū_{i-1} + α ū_i  for j = 1..n-p  (guarantees Schoenberg–Whitney)
    """
    p, n_int = degree, n_ctrl - degree - 1
    if n_int < 0:
        raise ValueError("n_ctrl must be > degree")
    if knots == "uniform":
        interior = np.linspace(0.0, 1.0, n_int + 2)[1:-1]
    elif knots == "average":
        m, n = len(u) - 1, n_ctrl - 1
        d = (m + 1) / (n - p + 1)
        j = np.arange(1, n - p + 1)
        i = np.floor(j * d).astype(int)
        alpha = j * d - i
        interior = (1.0 - alpha) * u[i - 1] + alpha * u[i]
    else:
        raise ValueError(f"unknown knots {knots!r}")
    return np.concatenate([np.zeros(p + 1), interior, np.ones(p + 1)])


def _solve_ls(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """min ||A c - B||: normal equations (A^T A is small and SPD when Schoenberg–Whitney holds, which it does
    for the app's dense samples); lstsq fallback for degenerate sample sets."""
    try:
        return np.linalg.solve(A.T @ A, A.T @ B)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, B, rcond=None)[0]


def bspline_fit(
    poly,
    degree: int = 3,
    n_ctrl: int = 10,
    param: str = "centripetal",
    knots: str = "uniform",
    fix_ends: bool = False,
    return_details: bool = False,
):
    """Replica of NI `1D B-Spline Fit.vi` (Best B-Spline Fit X/Y): unweighted least-squares parametric
    B-spline of `degree` with `n_ctrl` control points through the (x, y) points, evaluated at the data
    parameters -> (M, 2) float64 (same length as the input).

    fix_ends=False (default): plain least squares over all control points; the curve's endpoints then miss
        the first/last data point by O(10 px) for the app's polylines (a junction "jump" if NI does this).
    fix_ends=True: Piegl–Tiller global approximation (A9.7): c_0 = P_0, c_{n-1} = P_{M-1}, least squares on
        the interior control points -> the curve interpolates both ends exactly.
    Which one `lvanlys.dll` implements is unknown (❓) — the simulator randomises it.

    With return_details=True also returns dict(u=params, t=knots, c=control points (n_ctrl, 2), residue).
    """
    P = np.asarray(poly, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 2:
        raise ValueError("poly must be (M, 2)")
    M = len(P)
    if M < n_ctrl:
        raise ValueError(f"need at least n_ctrl={n_ctrl} points, got {M}")
    u = parameterise(P, param)
    t = knot_vector(u, degree, n_ctrl, knots)
    A = BSpline.design_matrix(u, t, degree).toarray()  # (M, n_ctrl), rows sum to 1
    if fix_ends:
        # interior unknowns only; move the pinned end control points to the right-hand side
        A_int = A[:, 1:-1]
        rhs = P - A[:, :1] * P[:1] - A[:, -1:] * P[-1:]
        c = np.empty((n_ctrl, 2))
        c[0], c[-1] = P[0], P[-1]
        c[1:-1] = _solve_ls(A_int, rhs)
    else:
        c = _solve_ls(A, P)
    fit = A @ c
    if not return_details:
        return fit
    residue = float(np.sum((fit - P) ** 2) / M)  # NI "residue" = weighted mean squared error 🟡
    return fit, {"u": u, "t": t, "c": c, "residue": residue}


@dataclass(frozen=True)
class GeneratedPath:
    seeds: np.ndarray  # (4, 2) int32
    ramp: np.ndarray  # (3n, 2) float64
    fit: np.ndarray  # (3n, 2) float64
    path: np.ndarray  # (3n-1, 2) float64  = fit[1:]

    @property
    def n(self) -> int:
        return len(self.ramp) // 3


def path_from_seeds(seeds, n: int, p: PathParams) -> GeneratedPath:
    """ramp + fit + drop-first for given seeds (random or loaded from a file)."""
    seeds = np.asarray(seeds, dtype=np.int32)
    ramp = ramp_polyline(seeds, n)
    fit = bspline_fit(ramp, p.degree, p.n_ctrl, p.param, p.knots, p.fix_ends)
    return GeneratedPath(seeds=seeds, ramp=ramp, fit=fit, path=fit[1:])


def generate_path_full(rng: np.random.Generator, last_pos, n: int, p: PathParams) -> GeneratedPath:
    """Random path from `last_pos` with seeds, ramp and fit exposed (for tests/plots)."""
    return path_from_seeds(sample_seeds(rng, last_pos, p), n, p)


def generate_path(rng: np.random.Generator, last_pos, n: int, p: PathParams) -> np.ndarray:
    """bspline_fit(ramp)[1:] -> (3n-1, 2) float64 (the app's `Generated Points`)."""
    return generate_path_full(rng, last_pos, n, p).path
