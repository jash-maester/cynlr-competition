"""LiveSacPolicy on the jpf-family variants: blend-gate SAC (act_dim 3, lead_delta) and residual on jpf / jpf_sa with
the flag_blue / jpf_diag / stall_diag / delay blocks and the diagnostics cache (command_first).  Same twin seed, same
packets, same instants: the live commands must equal the evaluation env's (chase.live.twin_check)."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from chase.classical import registry
from chase.live.sac_policy import LiveSacPolicy, export_bundle
from chase.live.twin_check import shadow_run

from .conftest import REPO, make_run

JPF_FEATURES = {"flag_history": 16, "flag_blue": 8, "jpf_diag": True, "command_first": True}
BLEND_ENV = {"action_mode": "blend", "base": "jpf", "shaping_in_window": False, "delay_features": {"enabled": True},
             "env_kw": {"inflight_guard": True}, "features": {**JPF_FEATURES, "lead_delta": True},
             "blend": {"scale_mult": 0.5}}
JPF_SA_ENV = {"action_mode": "residual", "base": "jpf_sa", "shaping_in_window": False,
              "delay_features": {"enabled": True}, "env_kw": {"inflight_guard": True},
              "features": {**JPF_FEATURES, "stall_diag": True}}
N_STEPS = 650  # >= 500 sent commands after the guard's withheld slots

REAL = {
    "blend_jpf": "blend_jpf_dr_pmix_smix_seed1_d4ec48",
    "residual_jpf_sa": "residual_jpf_sa_dr2_pmix_smix_seed0_e779b1",
}


@pytest.fixture(scope="module")
def jpf_runs(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("jpf_runs")
    return {"blend": make_run(root, "blend_jpf", env_over=BLEND_ENV, n_norm=200),
            "jpf_sa": make_run(root, "residual_jpf_sa", env_over=JPF_SA_ENV, n_norm=200)}


def _lead_knobs(ctrl) -> dict:
    lead = ctrl.base
    keys = registry.load_tuned()["lead"]["nominal"]
    return {k: getattr(lead, k) for k in keys if hasattr(lead, k)}


def test_blend_policy_matches_eval_env(jpf_runs):
    rd = jpf_runs["blend"]
    pol = LiveSacPolicy.from_run(rd)
    sp = pol.spec
    assert sp.action_mode == "blend" and sp.act_dim == 3 and sp.base == "jpf" and sp.scale_mult == 0.5
    assert pol.base_controller.expose_lead  # install_blend's switch
    gs: list[float] = []
    orig = pol.command

    def command(t, ts=None):
        out = orig(t, ts)
        gs.append(pol.last_g)
        return out

    pol.command = command
    r = shadow_run(pol, rd, N_STEPS, seed=100_000)
    assert r["n_sent"] >= 500, r
    assert r["n_mismatch"] == 0, r["mismatches"]
    assert r["mean_abs_a"] > 0.05
    assert min(gs) < 1.0  # the gate is really exercised (random actor: a_g < 0 on some commands)
    d = pol.diagnostics()
    assert {"blend_g", "blend_in_window", "jpf_in_window", "a_x"} <= set(d)


def test_residual_jpf_sa_policy_matches_eval_env(jpf_runs):
    rd = jpf_runs["jpf_sa"]
    pol = LiveSacPolicy.from_run(rd, profile="s_heavy")  # stalls: the stall block and jpf_sa's shifts move
    assert pol.spec.base == "jpf_sa" and pol.spec.features["stall_diag"]
    r = shadow_run(pol, rd, N_STEPS, seed=100_010, profile="s_heavy", speed=100, size=10.0)
    assert r["n_sent"] >= 500, r
    assert r["n_mismatch"] == 0, r["mismatches"]
    assert r["mean_abs_a"] > 0.05


def test_profile_aware_base_gets_leads_tuned_knobs(jpf_runs):
    """jpf / jpf_sa build their internal lead from the tuned table (registry.make(profile, tuned)), frozen into the
    spec: the live base must carry lead's tuned knobs, not lead's defaults."""
    pol = LiveSacPolicy.from_run(jpf_runs["jpf_sa"])
    assert pol.spec.tuned_table and "lead" in pol.spec.tuned_table
    ref = registry.make("jpf_sa", profile="nominal", tuned=True)
    assert _lead_knobs(pol.base_controller) == _lead_knobs(ref)
    default = registry.make("jpf_sa")
    assert _lead_knobs(pol.base_controller) != _lead_knobs(default)  # the knobs matter (else the test is vacuous)


def test_blend_bundle_roundtrip_without_training_code(jpf_runs, tmp_path):
    rd = jpf_runs["blend"]
    out = export_bundle(rd, tmp_path / "b")
    pb = LiveSacPolicy.from_bundle(out)
    assert pb.spec.action_mode == "blend" and pb.meta["selfcheck_max_abs_diff"] < 1e-6
    r = shadow_run(pb, rd, 600, seed=100_003)
    assert r["n_sent"] >= 500 and r["n_mismatch"] == 0, r["mismatches"]
    code = (
        "import sys; from chase.live.sac_policy import LiveSacPolicy; "
        f"p = LiveSacPolicy.from_bundle({str(out)!r}); "
        "from chase.classical.base import ControllerConfig; p.reset(ControllerConfig(speed=200, size=50.0)); "
        "p.observe(1000, 500, 400, 3, 4, False, False); print(p.command(6500)); "
        "bad = [m for m in ('chase.rl.residual', 'chase.rl.sac', 'chase.rl.trainer', 'chase.envs.chase_env', "
        "'chase.rl.replay', 'chase.envs.collector') if m in sys.modules]; assert not bad, bad"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=180,
                         check=False)
    assert res.returncode == 0, res.stderr[-2000:]


@pytest.mark.parametrize("key", sorted(REAL))
def test_real_jpf_family_runs_match_eval_env(key):
    rd = REPO / "runs" / REAL[key]
    if not (rd / "latest.pt").exists():
        pytest.skip(f"{REAL[key]} not present")
    pol = LiveSacPolicy.from_run(rd)
    r = shadow_run(pol, rd, 600, seed=100_000)
    assert r["n_sent"] >= 500 and r["n_mismatch"] == 0, r["mismatches"]
    assert np.isfinite(pol.last_a).all()
