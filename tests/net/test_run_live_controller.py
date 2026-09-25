"""scripts/run_live.py --policy controller against the in-process stub server (MVS gate)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from chase.logging import read_session

ROOT = Path(__file__).resolve().parents[2]


def _load_run_live():
    spec = importlib.util.spec_from_file_location("run_live", ROOT / "scripts" / "run_live.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_live"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_run_live_lead_on_the_command_clock(tmp_path):
    rl = _load_run_live()
    seconds, clock_ms = 3.0, 5.5
    args = rl.build_parser().parse_args(
        ["--backend", "stub", "--profile", "nominal", "--policy", "controller", "--controller", "lead",
         "--command-clock", str(clock_ms), "--seconds", str(seconds), "--speed", "200", "--size", "50",
         "--log", str(tmp_path / "lead"), "--quiet"])
    st = rl.run(args)
    # connection hygiene: no reconnects / desyncs / dropped commands; the stub saw no malformed frames
    assert st["reconnects"] == 0 and st["desyncs"] == 0 and st["dropped_commands"] == 0
    assert st["stub_server"]["bad_headers"] == 0 and st["stub_server"]["short_payloads"] == 0
    assert st["stub_server"]["configs"] == 1  # the 'C' frame at start
    assert st["packets"] > 0.7 * seconds / 0.0065  # ≈ 154 Hz stub TX
    # commands went out on the 5.5 ms clock (the guard may withhold a few when the 5 ms RX floor lags)
    n_ticks = seconds / (clock_ms / 1000.0)
    assert st["commands"] > 0.6 * n_ticks, st
    si = st["send_interval_ms"]
    assert 4.5 <= si["p50"] <= 7.5, si
    assert st["late_ticks"] < 0.05 * n_ticks
    c = st["controller"]
    assert c["inflight_source"] == "controller"  # lead has its own DelayEstimator
    assert st["obs_mode"] == "abs_diff" and c["obs_mode_used"] == "abs_diff"
    assert 0.0 <= c["paths"]["flagged_fraction"] < 1.0
    assert "d_hat_ms" in c["diagnostics_mean"]
    # the session log holds every packet and every command (+ the C frame)
    s = read_session(tmp_path / "lead")
    assert s.packets.num_rows == st["packets"] - st["skipped"]
    kinds = s.commands.column("kind").to_pylist()
    assert kinds.count("P") == st["commands"] and kinds.count("C") == 1
    t = np.asarray(s.commands.column("t_send_us").to_pylist()[1:], np.int64)
    assert np.all(np.diff(t) >= 4_500)  # never faster than the rate floor (5 ms - clock slack)
    assert s.meta["stats"]["commands"] == st["commands"] and s.meta["controller"] == "lead"


def test_run_live_echo_controller_uses_the_ack_guard(tmp_path):
    rl = _load_run_live()
    args = rl.build_parser().parse_args(
        ["--backend", "stub", "--profile", "nominal", "--policy", "controller", "--controller", "echo",
         "--command-clock", "2.0", "--seconds", "1.5", "--quiet"])
    st = rl.run(args)
    c = st["controller"]
    assert c["inflight_source"] == "ack_guard" and st["reconnects"] == 0
    # a 2 ms clock against the 5 ms RX floor: the guard (rate floor + acks) throttles to ≥ 5 ms between sends
    assert c["withheld"] > 0 and st["send_interval_ms"]["p50"] >= 4.9
    assert c["guard"]["guard_acked"] > 0
