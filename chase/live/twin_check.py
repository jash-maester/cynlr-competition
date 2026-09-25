"""Shadow check: drive a :class:`~chase.live.sac_policy.LiveSacPolicy` alongside the evaluation env on one twin seed.

:func:`shadow_run` builds the B = 1 env of ``chase.eval.harness`` for ``sac:<run dir>`` (``build_env_method``: the
training ``build_env`` + checkpoint + frozen normaliser, deterministic actor), hooks the env's packet ingestion so
the live policy ``observe``s exactly the packets the env ingests (same arrival times, raw bytes 8-15), and before
every env step on which the env's in-flight guard lets a 'P' out asks the live policy for its command at the same
observation / send instants (``command(t_now, t_send)``; withheld steps are skipped: the live driver never asks
for a command it will not send).  The env's command of that step is the reference.  Nothing in ``chase/envs`` or
``chase/eval`` is modified (instance-level hook only).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["shadow_run"]


def shadow_run(policy, run_dir: str | Path, n_steps: int = 1000, *, seed: int = 100_000, profile: str = "nominal",
               speed: int = 200, size: float = 50.0, command_clock_ms: float | None = 5.5, ckpt: str = "latest",
               stop_on_mismatch: bool = False) -> dict[str, Any]:
    """Run ``n_steps`` env steps; returns counts, the first mismatches and the policy's latency stats."""
    from chase.classical.base import ControllerConfig
    from chase.eval.harness import MethodSpec, build_env_method

    spec = MethodSpec("sac", "sac", run_dir=str(run_dir), ckpt=ckpt)
    env, act, _base = build_env_method(spec, profile, int(speed), float(size), command_clock_ms)
    policy.reset(ControllerConfig(speed=int(speed), size=float(size)))
    guards = getattr(env, "guards", None)
    if guards and hasattr(policy, "attach_guard"):
        policy.attach_guard(guards[0])
    orig = env._ingest_packet

    def ingest(pkt, mask):
        orig(pkt, mask)
        if mask is None or bool(np.asarray(mask).reshape(-1)[0]):
            policy.observe(int(pkt.t_us[0]), int(pkt.gx[0]), int(pkt.gy[0]), int(pkt.f8[0]), int(pkt.f9[0]),
                           bool(pkt.ex[0]), bool(pkt.ey[0]))

    env._ingest_packet = ingest  # type: ignore[method-assign]
    t0 = time.perf_counter()
    obs, _ = env.reset(seed=int(seed))
    n_sent = n_withheld = n_mis = 0
    max_d = 0
    mismatches: list[dict[str, Any]] = []
    errs: list[float] = []
    abs_a: list[float] = []
    for k in range(int(n_steps)):
        send_ok = getattr(env, "send_ok", None)
        send = True if send_ok is None else bool(send_ok[0])
        live = None
        if send:
            live = policy.command(int(env.state.t_now[0]), int(env.t_send_next[0]))
        a = act(obs)
        obs, _r, _te, _tr, info = env.step(a)
        errs.extend(e for _b, _pid, e, _n in info["path_done"])
        w = info.get("withheld")
        if w is not None and bool(np.asarray(w).reshape(-1)[0]):
            n_withheld += 1
            continue
        if live is None:  # the env sent although its guard verdict said no: cannot happen, record it
            mismatches.append({"step": k, "live": None, "env": tuple(int(v) for v in info["cmd"][0])})
            n_mis += 1
            continue
        n_sent += 1
        ref = (int(info["cmd"][0, 0]), int(info["cmd"][0, 1]))
        abs_a.append(float(np.abs(np.asarray(a, np.float64)[0, :2]).mean()))
        if live != ref:
            n_mis += 1
            d = max(abs(live[0] - ref[0]), abs(live[1] - ref[1]))
            max_d = max(max_d, d)
            if len(mismatches) < 10:
                mismatches.append({"step": k, "live": live, "env": ref, "d_px": d})
            if stop_on_mismatch:
                break
    return {
        "n_steps": k + 1, "n_sent": n_sent, "n_withheld": n_withheld, "n_mismatch": n_mis,
        "mismatch_frac": n_mis / max(n_sent, 1), "max_d_px": max_d, "mismatches": mismatches,
        "mean_abs_a": float(np.mean(abs_a)) if abs_a else 0.0, "paths_done": len(errs),
        "path_error_pct": [round(e, 2) for e in errs], "seconds": time.perf_counter() - t0,
        "latency": policy.latency_stats() if hasattr(policy, "latency_stats") else {},
        "guard_on": bool(guards),
    }
