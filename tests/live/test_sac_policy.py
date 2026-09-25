"""LiveSacPolicy == the training / evaluation env path (same twin seed, same packets, same instants)."""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from chase.classical.base import ControllerConfig
from chase.live.sac_policy import BUNDLE_FILES, LiveSacPolicy, export_bundle
from chase.live.twin_check import shadow_run

from .conftest import REAL_RUN, REPO

N_STEPS = 700  # >= 500 sent commands after the guard's withheld slots


@pytest.mark.parametrize("variant", ["residual", "residual_delay_guardobs", "pure"])
def test_live_policy_matches_eval_env(synthetic_runs, variant):
    rd = synthetic_runs[variant]
    pol = LiveSacPolicy.from_run(rd)
    assert pol.actor_kind == "torchscript"
    r = shadow_run(pol, rd, N_STEPS, seed=100_000)
    assert r["n_sent"] >= 500, r
    assert r["n_mismatch"] == 0, r["mismatches"]
    assert r["mean_abs_a"] > 0.05  # the residual is really exercised (random, non-zero actor)
    lat = r["latency"]["command_us"]
    assert lat["n"] == r["n_sent"] and lat["p50"] < 20_000  # no blow-up (the < 1 ms target: NOTES_live.md)


def test_eager_actor_matches_too(synthetic_runs):
    rd = synthetic_runs["residual"]
    r = shadow_run(LiveSacPolicy.from_run(rd, actor="eager"), rd, 600, seed=100_001)
    assert r["n_sent"] >= 500 and r["n_mismatch"] == 0, r["mismatches"]


@pytest.mark.skipif(not (REAL_RUN / "latest.pt").exists(), reason="trained run not present")
def test_real_run_matches_eval_env_and_bundle(tmp_path):
    pol = LiveSacPolicy.from_run(REAL_RUN)
    r = shadow_run(pol, REAL_RUN, N_STEPS, seed=100_000)
    assert r["n_sent"] >= 500 and r["n_mismatch"] == 0, r["mismatches"]
    out = export_bundle(REAL_RUN, tmp_path / "bundle")
    pb = LiveSacPolicy.from_bundle(out)
    assert pb.meta["selfcheck_max_abs_diff"] == 0.0
    rb = shadow_run(pb, REAL_RUN, 600, seed=100_002)
    assert rb["n_sent"] >= 500 and rb["n_mismatch"] == 0, rb["mismatches"]


def test_bundle_roundtrip_and_fallback(synthetic_runs, tmp_path):
    rd = synthetic_runs["residual_delay_guardobs"]
    out = export_bundle(rd, tmp_path / "b", manifest_extra={"note": "test"})
    for name in BUNDLE_FILES.values():
        assert (out / name).exists(), name
    man = json.loads((out / "manifest.json").read_text())
    assert man["run_id"] == rd.name and man["ckpt_step"] == 123 and man["note"] == "test"
    assert set(man["files"]) >= {"actor_ts", "normalizer", "policy"}
    pb = LiveSacPolicy.from_bundle(out)
    assert pb.spec.guard["obs"] and pb.spec.delay_features["enabled"]
    r = shadow_run(pb, rd, 600, seed=100_003)
    assert r["n_sent"] >= 500 and r["n_mismatch"] == 0, r["mismatches"]
    # a broken TorchScript file falls back to the eager state dict (auto), and still passes the self-check
    (out / "actor.ts").write_bytes(b"not a torchscript archive")
    pe = LiveSacPolicy.from_bundle(out)
    assert pe.actor_kind == "eager" and "torchscript_error" in pe.meta
    with pytest.raises((RuntimeError, ValueError)):
        LiveSacPolicy.from_bundle(out, actor="torchscript")
    # a tampered actor fails the self-check
    st = torch.load(out / "actor_state.pt", weights_only=False)
    st["state_dict"]["net.0.bias"] += 1.0
    torch.save(st, out / "actor_state.pt")
    with pytest.raises(RuntimeError, match="self-check"):
        LiveSacPolicy.from_bundle(out, actor="eager")


def test_bundle_loader_imports_no_training_code(synthetic_runs, tmp_path):
    out = export_bundle(synthetic_runs["residual"], tmp_path / "b")
    code = (
        "import sys; from chase.live.sac_policy import LiveSacPolicy; "
        f"p = LiveSacPolicy.from_bundle({str(out)!r}); "
        "from chase.classical.base import ControllerConfig; p.reset(ControllerConfig(speed=200, size=50.0)); "
        "p.observe(1000, 500, 400, 3, 4, False, False); print(p.command(6500)); "
        "bad = [m for m in ('chase.rl.residual', 'chase.rl.sac', 'chase.rl.trainer', 'chase.envs.chase_env', "
        "'chase.rl.replay', 'chase.envs.collector') if m in sys.modules]; assert not bad, bad"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120,
                         check=False)
    assert res.returncode == 0, res.stderr[-2000:]


def test_sent_hook_tracks_the_dithered_command(synthetic_runs):
    pol = LiveSacPolicy.from_run(synthetic_runs["residual"])
    pol.reset(ControllerConfig(speed=200, size=50.0))
    t = 1_000_000
    for k in range(12):  # a few packets of a still green, then commands
        pol.observe(t + 6500 * k, 500, 400, 12, 12, False, False)
    x, y = pol.command(t + 80_000)
    pol.sent(t + 80_000, x, y + 1)  # the backend dithered y
    assert tuple(pol.ob.cmd_xy[0, 0]) == (x, y + 1)
    base = pol.base_controller
    last = base.delay.log[-1]
    assert (last.x, last.y) == (x, y + 1)  # sync_base: the base's delay log holds what went on the wire
    assert pol.n_sent_fixups == 1
    pol.sent(t + 80_000, x, y + 1)  # idempotent
    assert pol.n_sent_fixups == 1
    d = pol.diagnostics()
    assert {"a_x", "a_y", "abs_a", "policy_cmd_us", "d_hat_ms", "n_junctions"} <= set(d)
    lat = pol.latency_stats()
    assert lat["command_us"]["n"] == 1 and lat["observe_us"]["n"] == 12


def test_reset_blue_pos_seeds_the_vote(synthetic_runs):
    pol = LiveSacPolicy.from_run(synthetic_runs["pure"])
    pol.reset(ControllerConfig(speed=100, size=10.0, obs_mode="blue_pos"))
    assert bool(pol.ob.mode_blue[0]) and pol.bank is None
    assert pol.two_t[0] > 0 and int(pol.sg[0]) == 6
    pol.observe(1000, 500, 400, 480, 390, False, False)
    x, y = pol.command(7000)
    assert 0 < x < 1600 and 0 < y < 1200
    assert np.isfinite(pol.last_a).all()
