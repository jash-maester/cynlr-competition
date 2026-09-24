from pathlib import Path

import numpy as np
import pytest
import yaml

from chase.sim import bounds as bd

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def spec():
    return yaml.safe_load((ROOT / "configs" / "spec.yaml").read_text())


@pytest.fixture(scope="module")
def sc(spec):
    return spec["scoring"]


# SPEC §3 table: 2T on Pb (px) for speed × size
TABLE = {
    (100, 10): 45.6, (100, 50): 48.8, (100, 100): 52.8,
    (200, 10): 34.4, (200, 50): 37.6, (200, 100): 41.6,
    (300, 10): 23.2, (300, 50): 26.4, (300, 100): 30.4,
    (500, 10): 0.8, (500, 50): 4.0, (500, 100): 8.0,
}  # fmt: skip


def test_tolerance_table(sc):
    for (speed, size), two_t in TABLE.items():
        assert 2 * bd.tolerance(speed, size, sc) == pytest.approx(two_t, abs=1e-9)
    # vectorised over a batch, and bare-number dicts are accepted too
    sp = np.array([100, 500.0])
    sz = np.array([10, 100.0])
    assert np.allclose(2 * bd.tolerance(sp, sz, sc), [45.6, 8.0])
    bare = {k: v["value"] for k, v in sc.items() if isinstance(v, dict) and "value" in v}
    assert bd.tolerance(200, 50, bare) == bd.tolerance(200, 50, sc)


def test_green_size():
    assert bd.green_size(100) == 56 and bd.green_size(10) == 6 and bd.green_size(50) == 28
    assert bd.green_size(50.2556) == 28  # spec default size
    g = bd.green_size(np.array([10, 100.0]))
    assert g.dtype == np.int32 and g.tolist() == [6, 56]


def test_target_blue_broadcasts():
    pg = np.array([[100, 200], [300, 400]], dtype=np.int32)
    sg = np.array([56, 6])
    t = bd.target_blue(pg, sg)
    assert t.dtype == np.int32 and t.tolist() == [[136, 236], [286, 386]]
    assert bd.target_blue(np.array([10, 10]), 28).tolist() == [18, 18]


@pytest.mark.parametrize("strict", [True, False])
def test_target_inside_and_beyond_tolerance_outside(sc, strict):
    speeds = np.array([100, 200, 300, 400, 500])
    sizes = np.array([10, 30, 50, 75, 100])
    S, Z = np.meshgrid(speeds, sizes, indexing="ij")
    S, Z = S.ravel(), Z.ravel()
    rng = np.random.default_rng(0)
    pg = rng.integers(28, 1100, size=(S.size, 2)).astype(np.int32)
    sg = bd.green_size(Z)
    T = bd.tolerance(S, Z, sc)
    pb = bd.target_blue(pg, sg)
    ex, ey = bd.flags(pg, pb, sg, 20, T, strict)
    assert ex.shape == (S.size,) and not ex.any() and not ey.any()
    # one pixel beyond the ±2T window on either axis -> flagged on that axis only
    off = np.ceil(2 * T + 1).astype(np.int32)
    for sign in (+1, -1):
        pbx = pb.copy()
        pbx[:, 0] += sign * off
        ex, ey = bd.flags(pg, pbx, sg, 20, T, strict)
        assert ex.all() and not ey.any()
        pby = pb.copy()
        pby[:, 1] += sign * off
        ex, ey = bd.flags(pg, pby, sg, 20, T, strict)
        assert ey.all() and not ex.any()


def test_strict_vs_non_strict_on_the_boundary(sc):
    # speed 500, size 50: 2T = 4.0 exactly -> pb = target + 4 gives D == T
    T = bd.tolerance(500, 50, sc)
    assert 2 * T == 4.0
    pg = np.array([[500, 500]], dtype=np.int32)
    sg = bd.green_size(50)
    pb = bd.target_blue(pg, sg) + np.array([4, -4])
    ex, ey = bd.flags(pg, pb, sg, 20, T, strict=True)
    assert not ex[0] and not ey[0]
    ex, ey = bd.flags(pg, pb, sg, 20, T, strict=False)
    assert ex[0] and ey[0]
    # within: 3 px is inside under both
    pb3 = bd.target_blue(pg, sg) + np.array([3, -3])
    assert not any(bd.flags(pg, pb3, sg, 20, T, False)[0]) and not any(bd.flags(pg, pb3, sg, 20, T, False)[1])
    # inside() agrees
    assert bd.inside(pg, pb3, sg, 20, T, True)[0]


def test_flags_match_spec_formula_on_random_inputs(sc):
    rng = np.random.default_rng(2)
    B = 2000
    pg = rng.integers(0, 1500, size=(B, 2)).astype(np.int32)
    pb = rng.integers(0, 1500, size=(B, 2)).astype(np.int32)
    size = rng.uniform(10, 100, B)
    speed = rng.integers(100, 501, B)
    sg = bd.green_size(size)
    T = bd.tolerance(speed, size, sc)
    ex, ey = bd.flags(pg, pb, sg, 20, T, True)
    # reference: |(Pg - Pb) + (Sg - Sb)| > 2T  (SPEC §3 consequence)
    ref = np.abs((pg - pb) + (sg[:, None] - 20)) > 2 * T[:, None]
    assert np.array_equal(ex, ref[:, 0]) and np.array_equal(ey, ref[:, 1])


def test_path_score_tick_reset_ratio():
    ps = bd.PathScore(3)
    assert ps.error_pct().tolist() == [0.0, 0.0, 0.0]
    for i in range(10):
        ps.tick(np.array([True, i % 2 == 0, False]))
    assert ps.ticks.tolist() == [10, 10, 10] and ps.err_cnt.tolist() == [10, 5, 0]
    assert ps.error_pct().tolist() == [100.0, 50.0, 0.0]
    # masked tick: only env 0 and 2 advance
    ps.tick(np.array([True, True, True]), active=np.array([True, False, True]))
    assert ps.ticks.tolist() == [11, 10, 11] and ps.err_cnt.tolist() == [11, 5, 1]
    ps.reset(np.array([False, True, False]))
    assert ps.ticks.tolist() == [11, 0, 11] and ps.err_cnt.tolist() == [11, 0, 1]
    assert ps.error_pct()[1] == 0.0
    ps.reset()
    assert not ps.ticks.any() and not ps.err_cnt.any()
    with pytest.raises(ValueError):
        ps.tick(np.array([True]))
