"""Instrumented twin of the active-sensing study: packet contents are attributed to the right tick."""
from __future__ import annotations

import numpy as np

from chase.analysis.blind_window import junction_matrix, window_stats
from chase.analysis.study import run_study


def test_full_oracle_scores_zero_and_packet_sources_are_exact():
    r = run_study("oracle", 100, 10, n_paths=3, seed=4242, window=0, first_pid=0)
    assert max(r.errors) == 0.0  # the tick schedule the junction policies use is the true one
    rows = {(int(t["pid"]), int(t["k"])): t for t in r.ticks}
    pk = r.packets
    n_s = n_f = 0
    for p in pk:
        key = (int(p["snap_pid"]), int(p["snap_k"]))
        if key in rows:  # stale snapshot = the green drawn at that tick
            t = rows[key]
            assert (int(p["gx"]), int(p["gy"])) == (int(t["gx"]), int(t["gy"]))
            n_s += 1
        key = (int(p["flag_pid"]), int(p["flag_k"]))
        if key in rows:  # fresh flags = the score of that tick with that blue
            t = rows[key]
            assert bool(p["ex"] | p["ey"]) == bool(t["flag"])
            assert (int(p["bx"]), int(p["by"])) == (int(t["bx"]), int(t["by"]))
            n_f += 1
    assert n_s > 0.9 * len(pk) and n_f > 0.9 * len(pk)
    # the snapshot is 36-72 ms (7-14 ticks) old: its tick lags the flags' tick
    same = (pk["snap_pid"] == pk["flag_pid"]) & (pk["snap_pid"] >= 0)
    lag = (pk["flag_k"] - pk["snap_k"])[same]
    assert 5 <= np.median(lag) <= 11


def test_lead_blind_window_statistics():
    r = run_study("lead", 100, 10, n_paths=4, seed=4243)
    pids, M = junction_matrix(r)
    assert M.shape == (3, 50) and list(pids) == [1, 2, 3]
    ws = window_stats(r, W=20)
    assert 0.0 <= ws["share_post_W"] <= 1.0
    assert abs(ws["err_pct"] - np.mean(r.errors[1:])) < 1e-9
