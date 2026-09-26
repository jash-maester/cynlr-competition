"""End to end: the supervisor (scripts/online_run.py) runs actor + learner subprocesses for ~60 s against an
in-process stub server (SingleTwin nominal, speed 200 / size 50, with a command clamp) and everything must work:
probe, shards, learner updates, weights reloaded by the actor, metrics rows, heartbeat, no exceptions and never an
out-of-box command outside the probe."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

from chase.online.common import load_config
from chase.sim.server import StubServerThread, make_twin

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_supervisor_end_to_end(tmp_path):
    online_run = _load_script("online_run")
    online_report = _load_script("online_report")
    overrides = {
        "learner": {"start_after_verified": 800, "verified_min": 800, "publish_every_s": 3.0, "metrics_every_s": 5.0,
                    "capacity": 50000, "checkpoint_every_s": 20.0, "updates_per_chunk": 20},
        "actor": {"metrics_every_s": 10.0, "status_every_s": 2.0},
        "supervisor": {"heartbeat_every_s": 2.0, "stop_grace_s": 30.0},
        "schedule": {"eval_every_min": 0.5, "eval_len_min": 0.15, "echo_every_min": 0.75, "echo_len_min": 0.1},
    }
    cfg = load_config(None, overrides)
    twin = make_twin("nominal", seed=3, speed=200, size=50, clamp_hi=(673, 700))
    run_dir = tmp_path / "run"
    with StubServerThread(twin, port=0, tx_period_ms=6.5) as srv:
        res = online_run.run_supervisor(run_dir, cfg, hours=60.0 / 3600.0, host="127.0.0.1", port=srv.port,
                                        log=lambda *a: None)
        oob = srv.stats.extra.get("oob_commands", 0)
        n_cmds = srv.stats.commands
    assert res["status"] == "stopped", res
    assert all(c["starts"] == 1 and c["last_exit"] == 0 for c in res["children"].values()), res
    # shards written and ingested
    ingested = list((run_dir / "shards" / "ingested").glob("*.npz"))
    assert len(ingested) >= 10
    # learner updates
    with open(run_dir / "learner_metrics.csv", encoding="utf-8") as f:
        lrows = list(csv.DictReader(f))
    assert int(lrows[-1]["updates"]) > 100, lrows[-1]
    assert (run_dir / "ckpt" / "latest.pt").exists()
    # the actor reloaded published weights
    ast = json.loads((run_dir / "actor_status.json").read_text(encoding="utf-8"))
    assert ast["weights_version"] >= 2 and ast["weight_loads"] >= 2, ast
    assert ast["exceptions"] == 0
    # metrics rows with the expected modes
    with open(run_dir / "metrics.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    modes = {r["mode"] for r in rows}
    assert {"probe", "echo", "train", "eval"} <= modes, modes
    assert float(rows[-1]["packets_per_s"]) > 50
    # heartbeat
    hb = json.loads((run_dir / "heartbeat.json").read_text(encoding="utf-8"))
    assert hb["status"] == "stopped" and hb["children"]["actor"]["restarts"] == 0
    # no exceptions / tracebacks in the child logs
    for name in ("actor", "learner"):
        text = (run_dir / "log" / f"{name}.out").read_text(encoding="utf-8")
        assert "Traceback" not in text and '"kind": "exception"' not in text, text[-2000:]
    # never out of the app's box, except the probe's far commands (<= 64)
    ev = [json.loads(line) for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    probes = [e for e in ev if e["kind"] == "probe_done"]
    assert probes, "no probe"
    n_far = sum(e["result"]["n_far"] for e in probes)
    assert oob <= n_far <= 64 * len(probes), (oob, n_far)
    assert n_cmds > 3000
    for e in probes:
        for a, clamp in ((0, 673), (1, 700)):
            if e["result"]["status"][a] == "ok":
                assert e["result"]["hi"][a] == clamp - 2
    # the morning report runs on it
    lines: list[str] = []
    online_report.report(run_dir, out=lines.append)
    assert any("EVAL windows" in ln for ln in lines)
