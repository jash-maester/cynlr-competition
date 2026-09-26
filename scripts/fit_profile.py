"""Fit a simulator timing profile from session logs (plans/08 "Checking the simulator", re/SPEC.md §7).

    uv run python scripts/fit_profile.py --log runs/sysid                       # passive/, step/, idle/ under it
    uv run python scripts/fit_profile.py --passive runs/sysid/passive --step runs/sysid/step --dry-run
    uv run python scripts/fit_profile.py --log runs/sysid --name windows --profiles configs/sim_profiles.yaml

Reads the parquet session logs written by ``scripts/sysid.py`` (or ``run_live.py --log``), estimates what
follows directly from packet / command timestamps, and writes (or replaces) the ``windows`` profile block in
``configs/sim_profiles.yaml`` — every other key is copied from ``nominal`` and marked so in the block's comment.

Fitted here (from timestamps only):
  tx_period, tx_jitter_sigma      median / robust σ of the packet inter-arrival
  tx_snapshot_refresh             median interval between distinct reported greens (noise-gated, ≥ 20 ms)
  obs_abs_diff                    which bytes-8-15 semantics explains the step test's commands
  rx_idle_jump                    the idle test: does the blue go to (0, 0) after ≥ 30 ms of silence
  cmd_effect_delay_ms (report)    step test: send → first packet showing the new command (p50 / p95)
TODO (need more than timestamps, left at the nominal value, listed in the block comment):
  ui_tick / ui_jitter_sigma       from the flag-transition timing (needs the tolerance sweep to make flags flip
                                  at a known cadence) or the per-tick step in the step-test greens
  rx_apply_floor / net_one_way    split of the measured command→effect delay (the rate test's backlog growth
                                  gives the floor: delay grows by (floor − send period) per command at 2×)
  stall_prob / stall_*            inter-arrival outliers > 3 × tx_period (reported, not fitted)
  junction_extra_ticks, tcp_speed_regenerates, strict_cmp, end_test_strict, obs_noise_sigma, pane size
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chase.logging import read_session

NOMINAL = "nominal"


# ---- packet-only statistics ------------------------------------------------------------------------------------
def _pct(a: np.ndarray) -> dict:
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "p50": round(float(np.percentile(a, 50)), 3), "p95": round(float(np.percentile(a, 95)), 3),
            "p99": round(float(np.percentile(a, 99)), 3), "min": round(float(a.min()), 3),
            "max": round(float(a.max()), 3), "mean": round(float(a.mean()), 3)}


def analyse_packets(packets, min_isi_ms: float = 20.0, noise_gate_px: float = 1.0) -> dict:
    """Timestamp statistics of a packets table (chase.logging PACKET_SCHEMA)."""
    t = np.asarray(packets.column("t_arrival_us").to_pylist(), np.int64)
    gx = np.asarray(packets.column("gx").to_pylist(), np.int64)
    gy = np.asarray(packets.column("gy").to_pylist(), np.int64)
    ex = np.asarray(packets.column("ex").to_pylist(), bool)
    ey = np.asarray(packets.column("ey").to_pylist(), bool)
    out: dict = {"n_packets": int(t.size), "seconds": round(float(t[-1] - t[0]) / 1e6, 3) if t.size > 1 else 0.0}
    if t.size < 3:
        return out
    ia = np.diff(t) / 1000.0
    out["inter_arrival_ms"] = _pct(ia)
    med = float(np.median(ia))
    mad = float(np.median(np.abs(ia - med))) * 1.4826
    out["tx_period"] = round(med, 3)
    out["tx_jitter_sigma"] = round(mad, 3)
    out["stall_like_gaps"] = {"n": int(np.sum(ia > 3 * med)), "threshold_ms": round(3 * med, 2),
                              "max_ms": round(float(ia.max()), 2)}
    # snapshot refresh: distinct reported greens, at least min_isi apart (a change sooner is per-packet noise)
    valid = (gx >= 28) & (gy >= 28)  # the app's uninitialised (0,0) snapshot is not a green
    changes = []
    t_last = None
    prev = None
    n_noise = 0
    for i in range(t.size):
        if not valid[i]:
            continue
        g = (int(gx[i]), int(gy[i]))
        if prev is None:
            prev, t_last = g, t[i]
            continue
        if g != prev:
            jump = max(abs(g[0] - prev[0]), abs(g[1] - prev[1]))
            since = (t[i] - t_last) / 1000.0
            if since < min_isi_ms or jump < noise_gate_px:
                n_noise += 1
            else:
                changes.append(since)
                t_last = t[i]
            prev = g
    ch = np.asarray(changes)
    out["snapshot_refresh_ms"] = _pct(ch)
    out["n_noise_changes"] = n_noise
    if ch.size >= 3:
        r = float(np.median(ch))
        # a refresh that produced no visible change looks like a 2R interval: fold multiples back
        k = np.maximum(1, np.rint(ch / r))
        out["tx_snapshot_refresh"] = round(float(np.median(ch / k)), 3)
    out["green_extremes"] = {"gx": [int(gx[valid].min()), int(gx[valid].max())] if valid.any() else None,
                             "gy": [int(gy[valid].min()), int(gy[valid].max())] if valid.any() else None}
    fl = ex | ey
    out["flagged_fraction"] = round(float(fl.mean()), 4)
    tr = np.flatnonzero(np.diff(fl.astype(np.int8)) != 0)
    if tr.size >= 2:
        dt = np.diff(t[tr + 1]) / 1000.0
        out["flag_transition_interval_ms"] = _pct(dt)
    out["ui_tick_TODO"] = "flag-transition histogram / step-test tick steps not implemented; nominal value kept"
    return out


# ---- step test: command → effect delay --------------------------------------------------------------------------
def _cands(mode: str, gx: int, gy: int, f8: int, f9: int) -> set[tuple[int, int]]:
    if mode == "blue_pos":
        return {(f8, f9)}
    return {(gx + sx * f8, gy + sy * f9) for sx in (-1, 1) for sy in (-1, 1)}


def analyse_step(packets, commands, box_lo: int = 28, max_wait_ms: float = 500.0) -> dict:
    """For every 'P' command whose value differs from the previous one: the delay to the first packet whose
    bytes 8-15 are consistent with the new command and not with the old one, under both obs-mode readings.
    The reading with more matches is the app's semantics (SPEC §7 item 2)."""
    t = np.asarray(packets.column("t_arrival_us").to_pylist(), np.int64)
    cols = {n: np.asarray(packets.column(n).to_pylist(), np.int64) for n in ("gx", "gy", "f8", "f9")}
    cmds = [(int(ts), float(a), float(b)) for ts, k, a, b in zip(*[commands.column(n).to_pylist()
                                                                    for n in ("t_send_us", "kind", "a", "b")])
            if k == "P"]
    out: dict = {"n_commands": len(cmds)}
    if len(cmds) < 2 or t.size == 0:
        return out
    steps = [(cmds[i][0], (int(cmds[i][1]), int(cmds[i][2])), (int(cmds[i - 1][1]), int(cmds[i - 1][2])))
             for i in range(1, len(cmds)) if (cmds[i][1], cmds[i][2]) != (cmds[i - 1][1], cmds[i - 1][2])]
    out["n_steps"] = len(steps)
    for mode in ("abs_diff", "blue_pos"):
        delays = []
        for ts, new, old in steps:
            i0 = int(np.searchsorted(t, ts))
            i1 = int(np.searchsorted(t, ts + int(max_wait_ms * 1000)))
            for i in range(i0, min(i1, t.size)):
                c = _cands(mode, int(cols["gx"][i]), int(cols["gy"][i]), int(cols["f8"][i]), int(cols["f9"][i]))
                if new in c and old not in c:
                    delays.append((t[i] - ts) / 1000.0)
                    break
        out[mode] = _pct(np.asarray(delays))
    a, b = out["abs_diff"]["n"], out["blue_pos"]["n"]
    out["obs_mode"] = "abs_diff" if a >= b and a > 0 else ("blue_pos" if b > 0 else "unknown")
    out["obs_abs_diff"] = out["obs_mode"] == "abs_diff"
    best = out[out["obs_mode"]] if out["obs_mode"] != "unknown" else {}
    out["cmd_effect_delay_ms"] = best
    out["split_TODO"] = "net_one_way vs rx_apply_floor not separated (needs the rate test); nominal values kept"
    return out


# ---- idle test ----------------------------------------------------------------------------------------------------
def analyse_idle(packets, commands, silence_ms: float = 30.0) -> dict:
    """After every gap ≥ ``silence_ms`` between commands: did the blue move to (0, 0) (abs_diff: f8 == gx and
    f9 == gy; blue_pos: f8 == f9 == 0) before the next command, and how long after the last send."""
    t = np.asarray(packets.column("t_arrival_us").to_pylist(), np.int64)
    cols = {n: np.asarray(packets.column(n).to_pylist(), np.int64) for n in ("gx", "gy", "f8", "f9")}
    ts = np.asarray([int(x) for x, k in zip(commands.column("t_send_us").to_pylist(),
                                            commands.column("kind").to_pylist()) if k == "P"], np.int64)
    out: dict = {"n_commands": int(ts.size)}
    if ts.size < 2 or t.size == 0:
        return out
    gaps = np.flatnonzero(np.diff(ts) >= silence_ms * 1000)
    out["n_silences"] = int(gaps.size)
    jumps = []
    for g in gaps:
        t_a, t_b = ts[g], ts[g + 1]
        i0, i1 = int(np.searchsorted(t, t_a)), int(np.searchsorted(t, t_b))
        for i in range(i0, min(i1, t.size)):
            at_origin = ((cols["f8"][i] == cols["gx"][i] and cols["f9"][i] == cols["gy"][i])
                         or (cols["f8"][i] == 0 and cols["f9"][i] == 0))
            if at_origin:
                jumps.append((t[i] - t_a) / 1000.0)
                break
    out["n_jumps_to_origin"] = len(jumps)
    out["silence_to_jump_ms"] = _pct(np.asarray(jumps))
    out["rx_idle_jump"] = bool(jumps) if gaps.size else None
    return out


# ---- profile writing ----------------------------------------------------------------------------------------------
def fit(passive: dict | None, step: dict | None, idle: dict | None, nominal: dict) -> tuple[dict, dict[str, str]]:
    """(profile dict, {key: source}) — fitted keys from the analyses, everything else from ``nominal``."""
    prof = dict(nominal)
    src = {k: "nominal (copied)" for k in nominal}
    if passive:
        if "tx_period" in passive:
            prof["tx_period"] = passive["tx_period"]
            src["tx_period"] = "passive: median packet inter-arrival"
            prof["tx_jitter_sigma"] = passive["tx_jitter_sigma"]
            src["tx_jitter_sigma"] = "passive: 1.4826 MAD of the inter-arrival"
        if "tx_snapshot_refresh" in passive:
            prof["tx_snapshot_refresh"] = passive["tx_snapshot_refresh"]
            src["tx_snapshot_refresh"] = "passive: median interval between distinct greens"
    if step and step.get("obs_mode") in ("abs_diff", "blue_pos"):
        prof["obs_abs_diff"] = bool(step["obs_abs_diff"])
        src["obs_abs_diff"] = f"step: {step['obs_mode']} explains {step[step['obs_mode']]['n']} of {step['n_steps']} steps"
    if idle and idle.get("rx_idle_jump") is not None:
        prof["rx_idle_jump"] = bool(idle["rx_idle_jump"])
        src["rx_idle_jump"] = f"idle: {idle['n_jumps_to_origin']} jumps to (0,0) in {idle['n_silences']} silences"
    for k in ("ui_tick", "ui_jitter_sigma", "rx_apply_floor", "net_one_way_median", "stall_prob",
              "junction_extra_ticks", "tcp_speed_regenerates", "strict_cmp", "end_test_strict", "obs_noise_sigma"):
        if k in src and src[k].startswith("nominal"):
            src[k] = "TODO (nominal kept)"
    return prof, src


def render_block(name: str, prof: dict, src: dict[str, str], notes: list[str]) -> str:
    lines = [f"{name}:" + " " * max(1, 32 - len(name) - 1) + "# fitted by scripts/fit_profile.py; see the comment per key"]
    for n in notes:
        lines.append(f"  # {n}")
    for k, v in prof.items():
        if k == "description":
            continue
        if isinstance(v, bool):
            vs = "true" if v else "false"
        elif isinstance(v, (list, tuple)):
            vs = "[" + ", ".join(str(x) for x in v) + "]"
        else:
            vs = f"{v}"
        pad = " " * max(1, 30 - len(k) - len(vs) - 4)
        lines.append(f"  {k}: {vs}{pad}# {src.get(k, '')}")
    desc = prof.get("description", "fitted from the Windows session logs")
    lines.insert(1, f"  description: {json.dumps(desc)}")
    return "\n".join(lines) + "\n"


def write_profile(path: Path, name: str, block: str) -> None:
    """Append or replace the ``name:`` top-level block in the YAML file, leaving everything else untouched."""
    text = path.read_text() if path.exists() else ""
    pat = re.compile(rf"^{re.escape(name)}:.*?(?=^\S|\Z)", re.DOTALL | re.MULTILINE)
    if pat.search(text):
        text = pat.sub(lambda _m: block + "\n", text, count=1)
    else:
        text = text.rstrip("\n") + "\n\n" + block
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--log", default=None, help="sysid output directory (passive/, step/, idle/ inside)")
    ap.add_argument("--passive", default=None, help="passive-log session directory")
    ap.add_argument("--step", default=None, help="step-test session directory")
    ap.add_argument("--idle", default=None, help="idle-test session directory")
    ap.add_argument("--profiles", default=str(ROOT / "configs" / "sim_profiles.yaml"))
    ap.add_argument("--name", default="windows", help="profile name to write")
    ap.add_argument("--base", default=NOMINAL, help="profile whose values fill the unfitted keys")
    ap.add_argument("--dry-run", action="store_true", help="print the block, do not write the yaml")
    ap.add_argument("--summary", default=None, help="write the analyses as JSON here")
    a = ap.parse_args(argv)
    import yaml

    base = Path(a.log) if a.log else None
    dirs = {k: Path(getattr(a, k)) if getattr(a, k) else (base / k if base else None) for k in ("passive", "step", "idle")}
    analyses: dict[str, dict | None] = {}
    for k, d in dirs.items():
        if d is None or not (d / "packets.parquet").exists():
            analyses[k] = None
            print(f"{k}: no log ({d})")
            continue
        s = read_session(d)
        if k == "passive":
            analyses[k] = analyse_packets(s.packets)
        elif k == "step":
            analyses[k] = {**analyse_packets(s.packets), **analyse_step(s.packets, s.commands)}
        else:
            analyses[k] = analyse_idle(s.packets, s.commands)
        print(f"{k}: {json.dumps(analyses[k], indent=1, default=str)}")
    if analyses["passive"] is None and analyses["step"] is not None:
        analyses["passive"] = analyses["step"]  # the step log's packets carry the same timing information
    profiles = yaml.safe_load(Path(a.profiles).read_text())
    nominal = dict(profiles[a.base])
    prof, src = fit(analyses["passive"], analyses["step"], analyses["idle"], nominal)
    notes = [f"base profile: {a.base}; logs: " + ", ".join(f"{k}={d}" for k, d in dirs.items() if d is not None)]
    st = (analyses.get("step") or {}).get("cmd_effect_delay_ms") or {}
    if st.get("n"):
        notes.append(f"measured command->effect delay: p50 {st['p50']} ms, p95 {st['p95']} ms (n={st['n']})")
    prof["description"] = f"fitted from Windows session logs ({a.base} for the unfitted keys)"
    block = render_block(a.name, prof, src, notes)
    print(block)
    if a.summary:
        Path(a.summary).write_text(json.dumps(analyses, indent=1, default=str), encoding="utf-8")
    if a.dry_run:
        return 0
    write_profile(Path(a.profiles), a.name, block)
    print(f"wrote profile {a.name!r} to {a.profiles}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
