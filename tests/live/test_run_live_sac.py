"""scripts/run_live.py --policy sac against the in-process stub server (3 s)."""
from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest

from chase.live.sac_policy import export_bundle
from chase.logging import read_session

from .conftest import REPO


def _load_run_live():
    spec = importlib.util.spec_from_file_location("run_live", REPO / "scripts" / "run_live.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_live"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_run_live_sac_bundle_on_the_command_clock(synthetic_runs, tmp_path):
    rl = _load_run_live()
    bundle = export_bundle(synthetic_runs["residual"], tmp_path / "bundle")
    seconds = 3.0
    args = rl.build_parser().parse_args(
        ["--backend", "stub", "--profile", "nominal", "--policy", "sac", "--bundle", str(bundle),
         "--seconds", str(seconds), "--log", str(tmp_path / "sac"), "--quiet"])
    st = rl.run(args)
    # the run's defaults were applied: its clock, cell and in-flight guard
    assert args.command_clock == 5.5 and (args.speed, args.size) == (200, 50.0)
    assert args.max_inflight == 1 and args.min_send_ms == 5.0
    assert st["reconnects"] == 0 and st["desyncs"] == 0 and st["dropped_commands"] == 0
    assert st["stub_server"]["bad_headers"] == 0 and st["stub_server"]["configs"] == 1
    c = st["controller"]
    n_ticks = seconds / 0.0055
    # the policy is consulted on the clock: every tick is a send or a guard-withheld send, no late-tick blow-up
    assert st["commands"] + c["withheld"] > 0.85 * n_ticks, st
    assert st["commands"] > 0.5 * n_ticks, st
    assert st["late_ticks"] < 0.05 * n_ticks
    assert 4.5 <= st["send_interval_ms"]["p50"] <= 7.5, st["send_interval_ms"]
    # ChaseEnv's default guard_inflight_source ('controller') counts a residual policy's in-flight commands with the
    # AckGuard's acks (the base's own estimator only in controller mode): the live driver must do the same
    assert c["controller"] == "sac" and c["inflight_source"] == "ack_guard"
    assert c["policy"]["source"] == "bundle" and c["policy"]["action_mode"] == "residual"
    lat = c["policy_latency_us"]["command_us"]
    assert lat["n"] == st["commands"] and lat["p50"] < 20_000
    assert "abs_a" in c["diagnostics_mean"] and c["diagnostics_mean"]["abs_a"] > 0
    assert 0.0 <= c["paths"]["flagged_fraction"] < 1.0
    s = read_session(tmp_path / "sac")
    kinds = s.commands.column("kind").to_pylist()
    assert kinds.count("P") == st["commands"] and kinds.count("C") == 1
    t = np.asarray(s.commands.column("t_send_us").to_pylist()[1:], np.int64)
    assert np.all(np.diff(t) >= 4_500)
    assert s.meta["policy"] == "sac" and s.meta["policy_source"] == "bundle"


def test_run_live_sac_needs_exactly_one_source(synthetic_runs, tmp_path):
    rl = _load_run_live()
    with pytest.raises(SystemExit):
        rl.run(rl.build_parser().parse_args(["--backend", "stub", "--policy", "sac", "--seconds", "0.1"]))
    with pytest.raises(SystemExit):
        rl.run(rl.build_parser().parse_args(
            ["--backend", "stub", "--policy", "sac", "--run", str(synthetic_runs["residual"]), "--bundle",
             str(tmp_path), "--seconds", "0.1"]))
