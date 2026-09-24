from pathlib import Path

import numpy as np
import pytest
import yaml

from chase.sim import path as sp

ROOT = Path(__file__).resolve().parents[2]
SEED_FILES = ROOT / "re" / "extracted" / "app" / "data"


@pytest.fixture(scope="module")
def spec():
    return yaml.safe_load((ROOT / "configs" / "spec.yaml").read_text())


@pytest.fixture(scope="module")
def params(spec):
    return sp.PathParams.from_spec(spec)


# ----------------------------------------------------------------------------------------------- primitives
def test_round_half_even_ties():
    x = np.array([0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, 0.49999, 0.50001, 1234.5, 1235.5])
    got = sp.round_half_even(x)
    assert got.dtype == np.int32
    assert got.tolist() == [0, 2, 2, 4, 0, -2, -2, 0, 1, 1234, 1236]


def test_clip_to_box_semantics():
    box = (28, 28, 1492, 1142)
    pos = np.array([[0, 0], [28, 28], [1492, 1142], [1493, 1143], [5000, -5], [700, 1141]], dtype=np.int32)
    got = sp.clip_to_box(pos, box)
    assert got.dtype == np.int32
    # lower bound inclusive; a value >= upper coerces to exactly the upper limit (NI: always to the exact limit)
    assert got.tolist() == [[28, 28], [28, 28], [1492, 1142], [1492, 1142], [1492, 28], [700, 1141]]
    # float input: rounded half-even then coerced
    f = sp.clip_to_box(np.array([[27.5, 1142.5], [1491.5, 28.5]]), box)
    assert f.tolist() == [[28, 1142], [1492, 28]]


@pytest.mark.parametrize(
    "name, expected",
    [("aaa", [(0, 0), (1479, 349), (633, 1116), (1093, 201)]), ("bbb", [(1100, 189), (1031, 112), (309, 473), (937, 652)])],
)
def test_load_seed_file(name, expected):
    f = SEED_FILES / name
    if not f.exists():
        pytest.skip("extracted seed files not present")
    s = sp.load_seed_file(f)
    assert s.dtype == np.int32 and s.shape == (4, 2)
    assert [tuple(r) for r in s.tolist()] == expected


def test_load_seed_file_rejects_bad_length(tmp_path):
    bad = tmp_path / "x"
    bad.write_bytes(b"\x00\x00\x00\x02" + b"\x00" * 8)  # says 2 pairs, holds 1
    with pytest.raises(ValueError):
        sp.load_seed_file(bad)


# ----------------------------------------------------------------------------------------------- seeds / ramp
def test_seeds_in_bounds_and_first_is_last_pos(params):
    rng = np.random.default_rng(0)
    w, h = params.seed_range
    for _ in range(200):
        last = (int(rng.integers(0, params.pane_w)), int(rng.integers(0, params.pane_h)))
        s = sp.sample_seeds(rng, last, params)
        assert s.shape == (4, 2) and s.dtype == np.int32
        assert tuple(s[0]) == last
        assert np.all(s[1:, 0] >= params.inset) and np.all(s[1:, 0] <= params.inset + w)
        assert np.all(s[1:, 1] >= params.inset) and np.all(s[1:, 1] <= params.inset + h)


def test_seeds_are_uniform_over_the_inset_box(params):
    rng = np.random.default_rng(1)
    pts = np.concatenate([sp.sample_seeds(rng, (0, 0), params)[1:] for _ in range(4000)])
    w, h = params.seed_range
    # mean of U[inset, inset+w) ≈ inset + w/2 (tolerance: 4 sigma of the mean of 12000 samples)
    for ax, span in ((0, w), (1, h)):
        tol = 4 * span / np.sqrt(12 * len(pts))
        assert abs(pts[:, ax].mean() - (params.inset + span / 2)) < tol


def test_seeds_deterministic(params):
    a = sp.sample_seeds(np.random.default_rng(7), (10, 20), params)
    b = sp.sample_seeds(np.random.default_rng(7), (10, 20), params)
    assert np.array_equal(a, b)


def test_ramp_endpoints_and_count():
    seeds = np.array([[0, 0], [100, 50], [20, 80], [60, 10]], dtype=np.int32)
    for n in (2, 5, 100, 500):
        r = sp.ramp_polyline(seeds, n)
        assert r.shape == (3 * n, 2) and r.dtype == np.float64
        for i in range(3):
            seg = r[i * n : (i + 1) * n]
            assert np.array_equal(seg[0], seeds[i]) and np.allclose(seg[-1], seeds[i + 1])
            # linear: constant increment (end-start)/(n-1)
            assert np.allclose(np.diff(seg, axis=0), (seeds[i + 1] - seeds[i]) / (n - 1))
        # joints duplicated
        assert np.allclose(r[n - 1], r[n]) and np.allclose(r[2 * n - 1], r[2 * n])


# ----------------------------------------------------------------------------------------------- spline fit
@pytest.mark.parametrize("n", [100, 500])
@pytest.mark.parametrize("fix_ends", [False, True])
def test_bspline_shape_endpoints_and_smoothness(n, fix_ends, params, spec):
    p = sp.PathParams.from_spec(spec, fix_ends=fix_ends)
    rng = np.random.default_rng(3)
    devs = []
    joints = [n - 1, 2 * n - 1]  # second differences straddling the duplicated joint samples
    skip = np.zeros(3 * n - 2, dtype=bool)
    for j in joints:
        skip[max(j - 1, 0) : j + 1] = True
    for _ in range(20):
        g = sp.generate_path_full(rng, (0, 0), n, p)
        assert g.fit.shape == (3 * n, 2) and g.fit.dtype == np.float64
        d0 = np.linalg.norm(g.fit[0] - g.seeds[0])
        d1 = np.linalg.norm(g.fit[-1] - g.seeds[-1])
        devs += [d0, d1]
        # duplicated ramp joints get (up to float drift of the ramp's last sample) equal centripetal
        # parameters -> the two consecutive fit points coincide: the green pauses one tick at each joint
        for j in joints:
            assert np.linalg.norm(g.fit[j] - g.fit[j + 1]) < 1e-3
        # smooth elsewhere: second differences (curvature × step², measured ≈ 0.14·step at n=100, 0.025·step at
        # n=500) stay far below the ≈ step-sized spike a polyline corner would produce
        step = np.linalg.norm(np.diff(g.fit, axis=0), axis=1).mean()
        d2 = np.linalg.norm(np.diff(g.fit, n=2, axis=0), axis=1)
        assert d2[~skip].max() < 0.3 * step
        # inner seeds: the curve passes near (cusps rounded, so not exactly) the intermediate seeds
        for s in g.seeds[1:3]:
            assert np.min(np.linalg.norm(g.fit - s, axis=1)) < 200
    if fix_ends:
        assert max(devs) < 1e-6, f"pinned ends must interpolate the seeds, got {max(devs):.2e} px"
    else:
        # plain least squares: endpoints miss the seeds by O(10 px) (measured: mean ≈ 16 px, max ≈ 46 px)
        assert max(devs) < 80.0, f"max endpoint deviation {max(devs):.2f} px"


def test_bspline_reproduces_a_cubic_exactly():
    # a single cubic polynomial curve lies in the spline space -> the least-squares fit is exact
    u = np.linspace(0, 1, 300)
    poly = np.stack([1 + 2 * u - 3 * u**2 + 0.5 * u**3, -1 + u**3], axis=1)
    fit = sp.bspline_fit(poly, degree=3, n_ctrl=10, param="uniform")
    assert np.allclose(fit, poly, atol=1e-9)


def test_bspline_details_and_knots():
    seeds = np.array([[0, 0], [1479, 349], [633, 1116], [1093, 201]])
    ramp = sp.ramp_polyline(seeds, 100)
    fit, d = sp.bspline_fit(ramp, return_details=True)
    assert d["c"].shape == (10, 2) and d["t"].shape == (14,) and d["u"].shape == (300,)
    assert d["u"][0] == 0.0 and d["u"][-1] == 1.0 and np.all(np.diff(d["u"]) >= 0)
    assert np.all(d["t"][:4] == 0) and np.all(d["t"][-4:] == 1)
    assert d["residue"] >= 0
    # parameters are centripetal: joints (zero chord) do not advance the parameter
    assert d["u"][99] == d["u"][100]
    # alternative knot placement also runs and gives a similar curve
    fit2 = sp.bspline_fit(ramp, knots="average")
    assert np.abs(fit2 - fit).max() < 60


def test_bspline_rejects_too_few_points():
    with pytest.raises(ValueError):
        sp.bspline_fit(np.zeros((5, 2)))


def test_parameterise_methods():
    P = np.array([[0, 0], [1, 0], [1, 0], [5, 0]], dtype=float)
    assert np.allclose(sp.parameterise(P, "uniform"), [0, 1 / 3, 2 / 3, 1])
    assert np.allclose(sp.parameterise(P, "chord"), [0, 0.2, 0.2, 1.0])
    assert np.allclose(sp.parameterise(P, "centripetal"), [0, 1 / 3, 1 / 3, 1.0])


# ----------------------------------------------------------------------------------------------- generate_path
@pytest.mark.parametrize("n", [100, 250, 500])
def test_generate_path_length_and_determinism(n, params):
    a = sp.generate_path(np.random.default_rng(11), (0, 0), n, params)
    b = sp.generate_path(np.random.default_rng(11), (0, 0), n, params)
    assert a.shape == (3 * n - 1, 2) and a.dtype == np.float64
    assert np.array_equal(a, b)
    c = sp.generate_path(np.random.default_rng(12), (0, 0), n, params)
    assert not np.array_equal(a, c)


def test_generate_path_is_fit_without_first_point(params):
    g = sp.generate_path_full(np.random.default_rng(5), (300, 300), 100, params)
    assert np.array_equal(g.path, g.fit[1:]) and g.n == 100


def test_path_from_loaded_seeds(params, spec):
    f = SEED_FILES / "aaa"
    if not f.exists():
        pytest.skip("extracted seed files not present")
    g = sp.path_from_seeds(sp.load_seed_file(f), 100, params)
    assert g.path.shape == (299, 2)
    # unconstrained fit of aaa: measured endpoint deviations 24.7 / 21.4 px
    assert np.linalg.norm(g.fit[0] - (0, 0)) < 40 and np.linalg.norm(g.fit[-1] - (1093, 201)) < 40
    gp = sp.path_from_seeds(sp.load_seed_file(f), 100, sp.PathParams.from_spec(spec, fix_ends=True))
    assert np.allclose(gp.fit[0], (0, 0)) and np.allclose(gp.fit[-1], (1093, 201))


def test_path_params_from_spec_and_validation(spec):
    p = sp.PathParams.from_spec(spec)
    assert (p.inset, p.degree, p.n_ctrl, p.param) == (28, 3, 10, "centripetal")
    assert p.seed_range == (p.pane_w - 56, p.pane_h - 56)
    with pytest.raises(ValueError):
        sp.PathParams(100, 100, param="polar")
    with pytest.raises(ValueError):
        sp.PathParams(100, 100, n_ctrl=3)
