"""FastOffset (chase/online/adapt.py): re-centres on a shifted hit interval, stays put inside a wide one."""
import numpy as np

from chase.online.adapt import FastOffset


def _run(fo: FastOffset, centre: float, half: float, n: int, rng, noise: float = 4.0) -> None:
    for _ in range(n):
        d = fo.c + fo.sweep(rng.uniform(0, 100)) + rng.normal(0, noise, 2)
        fo.decide((float(d[0]), float(d[1])))
        for _ in range(3):  # ~3 packets per decision
            hit = np.abs(d - centre) < half
            fo.on_packet(not hit[0], not hit[1])


def test_recentres_after_shift_and_is_stable():
    rng = np.random.default_rng(0)
    fo = FastOffset()
    _run(fo, 0.0, 37.6, 200, rng)
    assert np.all(np.abs(fo.c) < 5)                       # wide interval around 0: stays near 0
    _run(fo, -30.0, 10.0, 600, rng)                        # interval moved to -30 +- 10 (needs the sweep to find it)
    assert np.all(np.abs(fo.c + 30) < 8), fo.c
    assert np.all(np.abs(fo.c) <= fo.max_px)


def test_no_update_without_hits_and_break_segment():
    fo = FastOffset(min_decisions=2)
    fo.decide((5.0, 5.0))
    fo.on_packet(True, True)
    fo.break_segment()
    fo.on_packet(False, False)  # ignored: no open decision
    assert fo._n.sum() == 0 and np.all(fo.c == 0)
