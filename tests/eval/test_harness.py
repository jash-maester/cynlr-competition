"""End-to-end: a tiny grid through scripts/evaluate.py, path pairing between the two routes, the sanity SAC
checkpoint (when present) and the trace figures."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from chase.eval.harness import (
    REPO,
    MethodSpec,
    headline_table,
    load_results,
    paired_table,
    parse_methods,
    run_env_cell,
    run_method_cell,
    twin_seed,
)

sys.path.insert(0, str(REPO / "scripts"))
import evaluate as evaluate_script
import make_figures

SANITY_RUN = REPO / "runs" / "sanity4_nominal_s200z50_seed0_5f04bc"


def test_parse_methods_kinds_and_errors() -> None:
    specs = parse_methods(["echo", "env:lead", "oracle"])
    assert [(s.label, s.kind, s.ctrl) for s in specs] == [("echo", "grid", "echo"), ("env:lead", "env", "lead"),
                                                          ("oracle", "oracle", None)]
    with pytest.raises(KeyError):
        parse_methods(["nosuch"])
    with pytest.raises(FileNotFoundError):
        parse_methods(["sac:runs/does_not_exist"])
    with pytest.raises(ValueError):
        MethodSpec("x", "bogus")
    assert twin_seed(100_000) == int(np.random.default_rng(100_000).integers(0, 2**31))


def _fake_run(root: Path, name: str, tag: str, seed: int, speed, size) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(f"run: {{tag: {tag}}}\ntrain: {{seed: {seed}}}\n"
                                   f"env: {{speed: {speed}, size: {size}}}\n")
    return d


def test_sac_labels_carry_the_training_cell_and_never_collide(tmp_path: Path) -> None:
    """wf4 bug: residual (200,50) seeds and a residual (100,10) run share the tag -> the (100,10) run was dropped."""
    a0 = _fake_run(tmp_path, "a0", "residual_lead", 0, 200, 50)
    a1 = _fake_run(tmp_path, "a1", "residual_lead", 1, 200, 50)
    b0 = _fake_run(tmp_path, "b0", "residual_lead", 0, 100, 10)
    m = _fake_run(tmp_path, "m0", "residual_lead", 0, [100, 200], [10, 50])
    specs = parse_methods([f"sac:{a0},{a1}", f"sac:{b0}", f"sac:{m}"])
    sac = [s for s in specs if s.kind == "sac"]
    assert [s.label for s in sac] == ["sac:residual_lead@200x50/seed0", "sac:residual_lead@200x50/seed1",
                                      "sac:residual_lead@100x10/seed0", "sac:residual_lead@100+200x10+50/seed0"]
    assert [s.group for s in sac] == ["sac:residual_lead@200x50"] * 2 + ["sac:residual_lead@100x10",
                                                                          "sac:residual_lead@100+200x10+50"]
    assert [s.group for s in specs if s.kind == "sac_base"] == ["base:residual_lead@200x50"] * 2 + [
        "base:residual_lead@100x10", "base:residual_lead@100+200x10+50"]
    assert len({s.label for s in specs}) == len(specs) == 8  # nothing dropped
    # seeds of one (tag, cell) share a group even when listed in separate tokens
    assert {s.group for s in parse_methods([f"sac:{a0}", f"sac:{a1}"], with_base=False)} == {"sac:residual_lead@200x50"}
    with pytest.raises(ValueError, match="listed twice"):
        parse_methods([f"sac:{a0}", f"sac:{a0}"])
    dup = _fake_run(tmp_path, "dup", "residual_lead", 0, 200, 50)  # same tag, cell and seed, other dir
    with pytest.raises(ValueError, match="collides"):
        parse_methods([f"sac:{a0},{dup}"])


def test_tiny_grid_end_to_end_writes_json_and_md(tmp_path: Path) -> None:
    out = tmp_path / "results"
    rc = evaluate_script.main(["--methods", "echo", "lead", "--profiles", "ideal", "--cells", "200,50", "300,25",
                               "--paths", "4", "--tag", "tiny", "--baseline", "echo", "--out-dir", str(out),
                               "--n-boot", "200"])
    assert rc == 0
    js, md = out / "tiny.json", out / "tiny.md"
    assert js.exists() and md.exists()
    d = json.loads(js.read_text())
    assert d["meta"]["tag"] == "tiny" and len(d["results"]) == 4
    for r in d["results"]:
        assert len(r["errors"]) == 4 and 0.0 <= r["mean"] <= 100.0
        assert set(r["budget"]) == {"timing", "forecast", "dither_clip", "none"}
    seeds = {(r["name"], r["speed"]): r["extra"]["seed"] for r in d["results"]}
    assert seeds[("echo", 200)] == seeds[("lead", 200)] == 100_000 and seeds[("echo", 300)] == 100_001
    text = md.read_text()
    assert "## Headline" in text and "## Paired differences" in text and "| ideal | 200 | 50 | lead |" in text
    meta, results = load_results(js)
    assert meta["paths"] == 4 and headline_table(results, "ideal").count("\n") >= 4
    assert "Baseline: **echo**" in paired_table(results, "echo", n_boot=100)
    # lead beats echo on every path at this cell
    echo = next(r for r in results if r.name == "echo" and r.speed == 200)
    lead = next(r for r in results if r.name == "lead" and r.speed == 200)
    assert lead.mean < echo.mean


def test_grid_and_env_routes_see_the_same_paths() -> None:
    """Common random numbers: the twin behind run_cell (seeded with twin_seed) and the ChaseEnv twin generate
    the same path sequence, so the tick counts agree tick for tick and echo's per-path errors track closely."""
    n = 3
    g = run_method_cell(MethodSpec("echo", "grid", ctrl="echo"), "ideal", 200, 50.0, n_paths=n, seed=100_000)
    e = run_method_cell(MethodSpec("env:echo", "env", ctrl="echo"), "ideal", 200, 50.0, n_paths=n, seed=100_000)
    assert g.n_ticks == e.n_ticks and g.n_paths == e.n_paths == n
    assert g.extra["twin_seed"] == e.extra["twin_seed"] == twin_seed(100_000)
    assert np.max(np.abs(np.array(g.errors) - np.array(e.errors))) < 5.0  # same paths, slightly different timing
    assert e.extra["kind"] == "env" and e.extra["inflight_guard"]  # on by default on the command clock
    assert e.n_skipped >= 0 and e.extra["backlog_max"] <= 2


def test_oracle_is_perfect_in_ideal() -> None:
    r = run_method_cell(MethodSpec("oracle", "oracle"), "ideal", 200, 50.0, n_paths=2, seed=100_000)
    assert r.mean == 0.0 and r.pass_rate == 1.0 and r.n_flagged == 0


@pytest.mark.skipif(not (SANITY_RUN / "latest.pt").exists(), reason="sanity SAC checkpoint not present")
def test_sanity_sac_checkpoint_evaluates_on_one_cell() -> None:
    specs = parse_methods([f"sac:{SANITY_RUN}"])
    assert [s.kind for s in specs] == ["sac", "sac_base"] and specs[0].group == "sac:sanity4@200x50"
    rs = [run_method_cell(s, "nominal", 200, 50.0, n_paths=2, seed=100_000) for s in specs]
    for r in rs:
        assert r.n_paths == 2 and np.isfinite(r.mean) and np.isfinite(r.d_hat_ms) and r.extra["kind"] in ("sac", "sac_base")
    assert rs[0].n_ticks == rs[1].n_ticks  # paired with its own base
    assert rs[0].extra["ckpt"] == "latest" and rs[0].extra["run_dir"] == str(SANITY_RUN.resolve())
    # the residual with a = 0 is the base: same paths as env:lead.  Not bit-identical any more: the residual
    # route syncs the base's command log with the (box-clipped) command actually sent (sync_base_commands),
    # env:lead does not, so their dithers differ on clamped commands -- with the in-flight guard (default on
    # the command clock) the two delay estimators then also withhold different slots.
    base_env = run_method_cell(MethodSpec("env:lead", "env", ctrl="lead"), "nominal", 200, 50.0, n_paths=2,
                               seed=100_000)
    assert base_env.n_ticks == rs[1].n_ticks
    assert abs(np.mean(base_env.errors) - np.mean(rs[1].errors)) < 3.0


def test_trace_and_figures(tmp_path: Path) -> None:
    res, tr = run_env_cell(MethodSpec("env:lead", "env", ctrl="lead"), "ideal", 200, 50.0, n_paths=2,
                           seed=100_000, trace=True)
    assert tr["ticks"].size == res.n_ticks and tr["steps"].size > 0 and tr["applies"].size > 0
    assert set(np.unique(tr["ticks"]["path_id"])) == {0, 1}
    assert np.all(tr["applies"]["d_ms"] >= 0) and np.isfinite(tr["err_tol"]).all()
    written = make_figures.trace_figures(["env:lead"], "ideal", (200, 50.0), 100_000, 2, 1, tmp_path, "t_")
    assert len(written) == 3 and all(p.exists() and p.stat().st_size > 0 for p in written)


def test_sac_eval_env_pins_cell_despite_training_mix(tmp_path):
    """A run trained with cell/profile mixing must be evaluated on exactly the requested cell and profile."""
    import yaml

    from chase.eval.harness import MethodSpec, build_env_method
    from chase.rl.residual import EnvSpec

    es = EnvSpec()
    d = es.to_dict() if hasattr(es, "to_dict") else dict(vars(es))
    d.update(cells=[[200, 50.0], [100, 10.0], [300, 25.0]], cell_weights=[0.4, 0.3, 0.3],
             profile_mix={"nominal": 0.6, "harsh": 0.4})
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"env": d}))
    for spd, sz in [(100, 10.0), (300, 25.0)]:
        env, _, _ = build_env_method(MethodSpec(kind="sac_base", label="x", run_dir=str(tmp_path)),
                                     "nominal", spd, sz, 5.5)
        env.reset(seed=100000)
        assert int(np.atleast_1d(env.cfg.speed)[0]) == spd and float(np.atleast_1d(env.cfg.size)[0]) == sz
        assert getattr(env, "randomiser", None) is None
