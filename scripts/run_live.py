"""Event-driven live client: the skeleton the classical controllers plug into.

    uv run python scripts/run_live.py --backend stub --policy echo --lead 20 --seconds 10 --log runs/live/echo
    uv run python scripts/run_live.py --host 192.168.1.5 --port 6102 --policy random --seconds 60
    uv run python scripts/run_live.py --backend replay --replay runs/live/echo --policy hold
    uv run python scripts/run_live.py --backend stub --profile nominal --policy controller --controller lead \\
        --command-clock 5.5 --speed 200 --size 50 --seconds 20 --log runs/live/lead
    uv run python scripts/run_live.py --policy controller --controller abg --controller-kw aim_frac=0.6 \\
        --tuned-cell nominal,200,50 --command-clock 5.5 --log runs/windows_day1
    uv run python scripts/run_live.py --backend stub --policy sac --run runs/<id> [--ckpt best] --seconds 20
    uv run python scripts/run_live.py --policy sac --bundle deploy/<name> --seconds 120 --log runs/windows_day1/sac

Legacy policies (echo / hold / random) compute one command per packet.  ``--policy controller`` drives any
``chase.classical.registry`` controller: ``observe()`` on every received packet (newest wins; older ones are
drained and counted), ``command(t)`` per packet or on the client command clock (``--command-clock`` ms; the
loop blocks in select() until the next packet or the next tick, never a sleeping poll), a generic in-flight
guard (no send while more than ``--max-inflight`` commands are unacknowledged — the controller's own count
when it has one, else acknowledgements from the packets' bytes 8–15 — plus a ``--min-send-ms`` rate floor and
a ``--max-idle-ms`` cap: SPEC §4), a 'C' frame at start with the configured speed / size, and the tuned
knobs of ``configs/classical_tuned.yaml`` for the profile of ``--tuned-cell`` (or ``--profile``).  At the end
it prints the app's Error % proxy per path (flagged packets / packets since the path start; boundaries from
the controller's junction events or a green jump), the send-interval statistics and the controller's mean
diagnostics.  Everything is logged with ``SessionLogger`` when ``--log`` is given.

``--policy sac`` drives a trained SAC run (``--run runs/<id> [--ckpt latest|best]``) or an exported bundle
(``--bundle deploy/<name>``, ``scripts/export_policy.py``) through the same controller path: it is a
``chase.live.sac_policy.LiveSacPolicy`` (base controller + the training observation / features + frozen
normaliser + TorchScript actor, identical commands to ``ChaseEnv`` / the eval harness).  Defaults follow the run:
the command clock, speed / size and the in-flight guard (``max_inflight`` / ``min_send_ms``) of its env, and the
base's tuned knobs of its training profile (``--tuned-cell`` overrides for ``--run``; a bundle's knobs are frozen,
``--controller-kw`` overrides single knobs of either).  The summary adds the policy's per-command latency.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chase.envs.backends.replay import ReplayBackend
from chase.envs.backends.tcp import TcpBackend
from chase.logging import SessionLogger
from chase.platform_timing import enable_high_res_timer, tune_process
from chase.protocol import Observation

DEFAULT_SPEED = 200
DEFAULT_SIZE = 50.0


def now_us() -> int:
    return time.perf_counter_ns() // 1000


def _spec() -> dict | None:
    try:
        import yaml

        return yaml.safe_load((ROOT / "configs" / "spec.yaml").read_text())
    except Exception:  # noqa: BLE001
        return None


def _pane_defaults() -> tuple[int, int, int]:
    s = _spec()
    if s is None:
        return 1520, 1170, 28
    g = s["geometry"]
    return int(g["pane_w"]["value"]), int(g["pane_h"]["value"]), int(g["clamp_margin"]["value"])


def parse_kw(items: list[str] | None) -> dict[str, Any]:
    """``k=v`` pairs → dict; values parsed as YAML scalars (ints, floats, bools, lists, strings)."""
    import yaml

    out: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--controller-kw expects k=v, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


# ---- legacy policies ------------------------------------------------------------------------------------
class EchoPolicy:
    """Command the reported green (+ optional lead along its motion direction)."""

    def __init__(self, lead: float = 0.0) -> None:
        self.lead = lead
        self._prev: tuple[int, int] | None = None
        self._dir = (0.0, 0.0)

    def __call__(self, o: Observation) -> tuple[int, int]:
        g = (o.gx, o.gy)
        if self._prev is not None and g != self._prev:
            dx, dy = g[0] - self._prev[0], g[1] - self._prev[1]
            n = (dx * dx + dy * dy) ** 0.5
            self._dir = (dx / n, dy / n)
        self._prev = g
        return round(o.gx + self.lead * self._dir[0]), round(o.gy + self.lead * self._dir[1])


class HoldPolicy:
    def __init__(self, x: int, y: int) -> None:
        self.xy = (x, y)

    def __call__(self, o: Observation) -> tuple[int, int]:
        return self.xy


class RandomPolicy:
    def __init__(self, box: tuple[int, int, int, int], seed: int) -> None:
        self.box = box
        self.rng = random.Random(seed)

    def __call__(self, o: Observation) -> tuple[int, int]:
        L, T, R, B = self.box
        return self.rng.randrange(L, R), self.rng.randrange(T, B)


# ---- Error % proxy from the packet flags -------------------------------------------------------------------
class PathStats:
    """Flagged packets / packets since the path start (the app scores once per UI tick; the packets sample
    that signal at ~150 Hz).  A path boundary is a junction event reported by the controller
    (``diagnostics()['n_junctions']`` increasing) or, failing that, a green jump larger than ``jump_px``."""

    def __init__(self, jump_px: float = 60.0) -> None:
        self.jump_px = float(jump_px)
        self.paths: list[tuple[int, int]] = []  # (packets, flagged) per completed path
        self.cur_n = 0
        self.cur_flag = 0
        self.total_n = 0
        self.total_flag = 0
        self.n_junction_events = 0
        self.n_jump_events = 0
        self._prev_g: tuple[int, int] | None = None
        self._use_jumps = True

    def boundary(self) -> None:
        if self.cur_n:
            self.paths.append((self.cur_n, self.cur_flag))
        self.cur_n = self.cur_flag = 0

    def observe(self, o: Observation) -> None:
        g = (o.gx, o.gy)
        if (self._use_jumps and self._prev_g is not None and g != self._prev_g
                and max(abs(g[0] - self._prev_g[0]), abs(g[1] - self._prev_g[1])) > self.jump_px):
            self.n_jump_events += 1
            self.boundary()
        self._prev_g = g
        f = int(bool(o.ex) or bool(o.ey))
        self.cur_n += 1
        self.cur_flag += f
        self.total_n += 1
        self.total_flag += f

    def junction(self) -> None:
        self.n_junction_events += 1
        self._use_jumps = False  # the controller knows the junctions: a jump is then just motion
        self.boundary()

    def summary(self) -> dict:
        errs = [100.0 * f / n for n, f in self.paths if n > 0]
        out = {
            "flagged_fraction": (self.total_flag / self.total_n) if self.total_n else None,
            "n_paths": len(errs),
            "path_error_pct": [round(e, 2) for e in errs],
            "path_packets": [n for n, _f in self.paths],
            "current_path_error_pct": (100.0 * self.cur_flag / self.cur_n) if self.cur_n else None,
            "n_junction_events": self.n_junction_events,
            "n_jump_events": self.n_jump_events,
        }
        if errs:
            a = np.asarray(errs)
            out.update(mean_error_pct=round(float(a.mean()), 3), p95_error_pct=round(float(np.percentile(a, 95)), 3),
                       pass_rate=round(float((a < 1.0).mean()), 3))
        return out


# ---- controller driver ---------------------------------------------------------------------------------------
class ControllerDriver:
    """Drives a ``chase.classical`` controller on the wire (see the module docstring)."""

    def __init__(self, ctrl, cfg, *, max_inflight: int = 1, min_send_ms: float = 5.0, max_idle_ms: float = 20.0,
                 jump_px: float = 60.0) -> None:
        from chase.classical.eval_grid import AckGuard

        self.ctrl = ctrl
        self.cfg = cfg
        self.guard = AckGuard(obs_mode=cfg.obs_mode, max_inflight=max_inflight, min_send_ms=min_send_ms,
                              max_idle_ms=max_idle_ms)
        self._sent_hook = getattr(ctrl, "sent", None)  # policies that track the command actually sent (dither)
        from chase.live.reach import ReachLimiter

        self.reach = ReachLimiter()  # learns the app's command clamp from bytes 8-15 (chase/live/reach.py)
        ctrl.reach = self.reach
        if hasattr(ctrl, "attach_guard"):
            ctrl.attach_guard(self.guard)
        self.paths = PathStats(jump_px)
        self.n_withheld = 0
        self.n_mode_switches = 0
        self._diag_sum: dict[str, float] = {}
        self._diag_n = 0
        self._junctions = 0
        self._has_junctions = False
        ctrl.reset(cfg)

    def own_inflight(self) -> int | None:
        """The controller's own in-flight count (``ctrl.delay.inflight``), looked up at every decision: controllers
        rebuild their estimator on ``reset`` (a reference taken at construction would go stale and read 0 forever)."""
        d = getattr(self.ctrl, "delay", None)
        return int(d.inflight) if d is not None and hasattr(d, "inflight") else None

    def set_obs_mode(self, mode: str) -> None:
        if mode in ("abs_diff", "blue_pos") and mode != self.cfg.obs_mode:
            self.cfg = replace(self.cfg, obs_mode=mode)
            self.ctrl.reset(self.cfg)
            self.guard.obs_mode = mode
            self.guard.reset()
            self.n_mode_switches += 1

    def observe(self, t_us: int, o: Observation) -> None:
        self.ctrl.observe(int(t_us), o.gx, o.gy, o.bx, o.by, bool(o.ex), bool(o.ey))
        self.guard.observe(t_us / 1000.0, o.gx, o.gy, o.bx, o.by)
        if self.cfg.obs_mode == "abs_diff":
            self.reach.observe(t_us / 1000.0, o.gx, o.gy, o.bx, o.by)
        self.paths.observe(o)

    def command(self, t_us: int) -> tuple[int, int] | None:
        """The controller's command for a send at ``t_us``, or None when the guard withholds the send."""
        own = self.own_inflight()
        if not self.guard.may_send(t_us / 1000.0, inflight=own):
            self.n_withheld += 1
            return None
        x, y = self.ctrl.command(int(t_us))
        return int(x), int(y)

    def sent(self, t_us: int, x: int, y: int) -> None:
        """Book-keep a command that went on the wire (``x, y`` after the backend's dither)."""
        if self._sent_hook is not None:
            self._sent_hook(int(t_us), int(x), int(y))
        self.guard.record_command(t_us / 1000.0, x, y)
        self.reach.record(t_us / 1000.0, x, y)
        try:
            d = {**self.ctrl.diagnostics(), **self.reach.diagnostics()}
        except Exception:  # noqa: BLE001 - a foreign controller's diagnostics must never stop the loop
            return
        self._diag_n += 1
        for k, v in d.items():
            if isinstance(v, (bool, np.bool_)):
                continue
            if isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v):
                self._diag_sum[k] = self._diag_sum.get(k, 0.0) + float(v)
        nj = d.get("n_junctions")
        if isinstance(nj, (int, float, np.integer, np.floating)):
            self._has_junctions = True
            nj = int(nj)
            while self._junctions < nj:
                self._junctions += 1
                self.paths.junction()

    def diagnostics_mean(self) -> dict[str, float]:
        n = max(self._diag_n, 1)
        return {k: round(v / n, 4) for k, v in sorted(self._diag_sum.items())}

    def summary(self) -> dict:
        extra = {}
        if hasattr(self.ctrl, "latency_stats"):
            extra["policy_latency_us"] = self.ctrl.latency_stats()
        if hasattr(self.ctrl, "describe"):
            extra["policy"] = self.ctrl.describe()
        return {
            **extra,
            "controller": getattr(self.ctrl, "name", type(self.ctrl).__name__),
            "obs_mode_used": self.cfg.obs_mode,
            "obs_mode_switches": self.n_mode_switches,
            "withheld": self.n_withheld,
            "inflight_source": "controller" if self.own_inflight() is not None else "ack_guard",
            "guard": self.guard.diagnostics(),
            "paths": self.paths.summary(),
            "diagnostics_mean": self.diagnostics_mean(),
        }


def build_controller(a: argparse.Namespace, obs_mode: str = "abs_diff"):
    """Registry controller + ControllerConfig from the CLI (tuned knobs for the tuned-cell / stub profile)."""
    from chase.classical import registry

    if not a.controller:
        raise SystemExit(f"--policy controller needs --controller NAME (one of: {', '.join(registry.available())})")
    tuned_profile = a.profile
    if a.tuned_cell:
        parts = [p.strip() for p in a.tuned_cell.split(",")]
        tuned_profile = parts[0]
        if len(parts) >= 2 and a.speed is None:
            a.speed = int(parts[1])
        if len(parts) >= 3 and a.size is None:
            a.size = float(parts[2])
    a.speed = DEFAULT_SPEED if a.speed is None else int(a.speed)
    a.size = DEFAULT_SIZE if a.size is None else float(a.size)
    kw = parse_kw(a.controller_kw)
    tuned = None if a.no_tuned else (registry.load_tuned() or None)
    knobs = dict((tuned or {}).get(a.controller, {}).get(tuned_profile, {}) or {})
    knobs.update(kw)
    ctrl = registry.make(a.controller, profile=tuned_profile, tuned=tuned, **kw)
    return ctrl, _controller_config(a, obs_mode), tuned_profile, knobs


def _controller_config(a: argparse.Namespace, obs_mode: str):
    from chase.classical.base import ControllerConfig

    s = _spec() or {}
    W, H, _M = _pane_defaults()
    tm = s.get("timing_ms", {})
    return ControllerConfig(
        speed=int(a.speed), size=float(a.size), pane_w_guess=W, pane_h_guess=H,
        tick_ms_guess=float(tm.get("ui_tick", {}).get("value", 5.5)),
        snapshot_ms_guess=float(tm.get("tx_snapshot_refresh", {}).get("value", 36.0)), obs_mode=obs_mode)


def _scalar(v, default):
    if isinstance(v, (list, tuple)):
        return v[0] if v else default
    return default if v is None else v


def build_sac(a: argparse.Namespace, obs_mode: str = "abs_diff"):
    """LiveSacPolicy (``--run`` or ``--bundle``) + ControllerConfig; fills the run's defaults into ``a``
    (speed / size / command clock / in-flight guard).  Returns ``(policy, cfg, info)``."""
    from chase.live.sac_policy import LiveSacPolicy

    if bool(a.run) == bool(a.bundle):
        raise SystemExit("--policy sac needs exactly one of --run runs/<id> or --bundle deploy/<name>")
    tuned_profile = None
    if a.tuned_cell:
        parts = [p.strip() for p in a.tuned_cell.split(",")]
        tuned_profile = parts[0]
        if len(parts) >= 2 and a.speed is None:
            a.speed = int(parts[1])
        if len(parts) >= 3 and a.size is None:
            a.size = float(parts[2])
    if a.run:
        pol = LiveSacPolicy.from_run(a.run, a.ckpt, profile=tuned_profile, actor=a.actor if a.actor != "auto"
                                     else "torchscript", threads=a.policy_threads)
    else:
        if tuned_profile is not None:
            print(f"note: --tuned-cell profile {tuned_profile!r} ignored with --bundle (knobs frozen at export)")
        pol = LiveSacPolicy.from_bundle(a.bundle, actor=a.actor, threads=a.policy_threads)
    kw = parse_kw(a.controller_kw)
    if kw:  # override single base knobs: rebuild with the merged knobs
        from dataclasses import replace as dc_replace

        spec = dc_replace(pol.spec, base_knobs={**pol.spec.base_knobs, **kw})
        pol = type(pol)(spec, pol.actor, pol.norm, actor_kind=pol.actor_kind, meta=pol.meta, threads=a.policy_threads)
    sp = pol.spec
    tc = sp.train_cell
    a.speed = int(_scalar(tc.get("speed"), DEFAULT_SPEED)) if a.speed is None else int(a.speed)
    a.size = float(_scalar(tc.get("size"), DEFAULT_SIZE)) if a.size is None else float(a.size)
    if a.command_clock is None:
        a.command_clock = tc.get("command_clock_ms")
    g = sp.guard or {}
    if a.max_inflight is None:
        a.max_inflight = int(g.get("max_inflight", 1)) if g.get("on", False) else 1_000_000
    if a.min_send_ms is None:
        a.min_send_ms = float(g.get("min_send_ms", 5.0))
    cells = [(int(c[0]), float(c[1])) for c in (tc.get("cells") or [])]  # runs trained on a cell mix
    trained = cells or [(_scalar(tc.get("speed"), None), _scalar(tc.get("size"), None))]
    if (a.speed, a.size) not in trained:
        print(f"WARNING: policy trained on (speed, size) in {trained}; running ({a.speed}, {a.size}) is out of "
              f"distribution")
    cfg = _controller_config(a, obs_mode)
    info = {"policy_source": "run" if a.run else "bundle", "run": a.run, "bundle": a.bundle, "ckpt": a.ckpt,
            **pol.describe(), "command_clock_ms": a.command_clock, "max_inflight": a.max_inflight,
            "min_send_ms": a.min_send_ms}
    return pol, cfg, info


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6102)
    ap.add_argument("--backend", choices=["tcp", "replay", "stub"], default="tcp",
                    help="stub = start an in-process stub server (FakeTwin / SingleTwin) and connect to it")
    ap.add_argument("--replay", default=None, help="log directory to replay (backend=replay)")
    ap.add_argument("--realtime", action="store_true", help="pace the replay on the wall clock")
    ap.add_argument("--policy", choices=["echo", "hold", "random", "controller", "sac"], default="echo")
    ap.add_argument("--lead", type=float, default=0.0, help="echo: px of lead along the green's motion")
    ap.add_argument("--hold", type=int, nargs=2, default=None, metavar=("X", "Y"))
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--log", default=None, help="output directory for packets/commands parquet + meta.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--profile", default="nominal", help="stub: twin profile (also the default tuned-knob profile)")
    ap.add_argument("--fake", action="store_true", help="stub: force FakeTwin instead of SingleTwin")
    ap.add_argument("--recv-timeout", type=float, default=0.05, help="s; select() timeout per loop")
    ap.add_argument("--speed", type=int, default=None, help="send a C frame with this speed at start")
    ap.add_argument("--size", type=float, default=None, help="send a C frame with this size at start")
    # controller mode
    ap.add_argument("--controller", default=None, help="registry name (lead, abg, poly, kalman_ca, imm, spline, hedge, echo)")
    ap.add_argument("--controller-kw", nargs="*", default=None, metavar="K=V", help="constructor knobs (override tuned)")
    ap.add_argument("--tuned-cell", default=None, metavar="PROFILE[,SPEED,SIZE]",
                    help="tuned knobs of this profile (configs/classical_tuned.yaml); SPEED,SIZE fill --speed/--size")
    ap.add_argument("--no-tuned", action="store_true", help="controller defaults, ignore classical_tuned.yaml")
    ap.add_argument("--command-clock", type=float, default=None, metavar="MS",
                    help="client command clock (ms); default: one command per packet")
    ap.add_argument("--max-inflight", type=int, default=None,
                    help="no send while more commands are unacknowledged (default 1; sac: the run's env guard)")
    ap.add_argument("--min-send-ms", type=float, default=None,
                    help="rate floor between sends (SPEC §4 RX floor; default 5; sac: the run's env guard)")
    ap.add_argument("--max-idle-ms", type=float, default=20.0, help="never stay silent longer (SPEC §4 idle event)")
    ap.add_argument("--jump-px", type=float, default=60.0, help="green jump that counts as a path boundary")
    ap.add_argument("--obs-mode", choices=["auto", "abs_diff", "blue_pos"], default="auto",
                    help="bytes 8-15 semantics; auto = start abs_diff and follow the backend's detection")
    # sac mode
    ap.add_argument("--run", default=None, help="sac: training run dir (runs/<id>: config.yaml + <ckpt>.pt)")
    ap.add_argument("--bundle", default=None, help="sac: exported bundle dir (scripts/export_policy.py)")
    ap.add_argument("--ckpt", default="latest", help="sac --run: checkpoint stem (latest | best)")
    ap.add_argument("--actor", choices=["auto", "torchscript", "eager"], default="auto",
                    help="sac: actor implementation (auto = TorchScript, eager fallback for bundles)")
    ap.add_argument("--policy-threads", type=int, default=1, help="sac: torch intra-op threads")
    ap.add_argument("--no-gc-freeze", action="store_true", help="skip gc.freeze() after setup")
    ap.add_argument("--quiet", action="store_true", help="no JSON dump at the end")
    return ap


def run(a: argparse.Namespace) -> dict:
    """Run one session; returns the stats dict (also printed unless --quiet)."""
    W, H, M = _pane_defaults()
    policy = None
    driver: ControllerDriver | None = None
    ctrl_info: dict = {}
    if a.policy == "controller":
        a.max_inflight = 1 if a.max_inflight is None else a.max_inflight
        a.min_send_ms = 5.0 if a.min_send_ms is None else a.min_send_ms
        ctrl, cfg, tuned_profile, knobs = build_controller(a, "abs_diff" if a.obs_mode == "auto" else a.obs_mode)
        driver = ControllerDriver(ctrl, cfg, max_inflight=a.max_inflight, min_send_ms=a.min_send_ms,
                                  max_idle_ms=a.max_idle_ms, jump_px=a.jump_px)
        ctrl_info = {"controller": a.controller, "tuned_profile": tuned_profile, "knobs": knobs,
                     "command_clock_ms": a.command_clock, "max_inflight": a.max_inflight}
        print(f"controller {a.controller} (tuned profile {tuned_profile}, knobs {knobs}) speed {a.speed} size {a.size} "
              f"clock {a.command_clock} ms inflight ≤ {a.max_inflight}")
    elif a.policy == "sac":
        ctrl, cfg, ctrl_info = build_sac(a, "abs_diff" if a.obs_mode == "auto" else a.obs_mode)
        driver = ControllerDriver(ctrl, cfg, max_inflight=a.max_inflight, min_send_ms=a.min_send_ms,
                                  max_idle_ms=a.max_idle_ms, jump_px=a.jump_px)
        print(f"sac {ctrl_info.get('run_id')} ({ctrl_info['policy_source']}, ckpt {ctrl_info.get('ckpt')}, "
              f"{ctrl_info['action_mode']} on {ctrl_info['base']}, actor {ctrl_info['actor']}) speed {a.speed} "
              f"size {a.size} clock {a.command_clock} ms inflight ≤ {a.max_inflight} floor {a.min_send_ms} ms")
    elif a.policy == "echo":
        policy = EchoPolicy(a.lead)
    elif a.policy == "hold":
        x, y = a.hold if a.hold else (W // 2, H // 2)
        policy = HoldPolicy(x, y)
    else:
        policy = RandomPolicy((M, M, W - M, H - M), a.seed)

    stub = None
    if a.backend == "stub":
        from chase.sim.server import StubServerThread, make_twin

        stub = StubServerThread(make_twin(a.profile, a.seed, prefer_real=not a.fake), "127.0.0.1", 0).start()
        a.host, a.port = stub.host, stub.port
        print(f"stub server on {a.host}:{a.port} ({type(stub.twin).__name__})")

    if a.backend == "replay":
        if not a.replay:
            raise SystemExit("--replay DIR is required with --backend replay")
        backend = ReplayBackend(a.replay, realtime=a.realtime)
    else:
        backend = TcpBackend(a.host, a.port)
    backend.connect()

    logger = SessionLogger(a.log, meta={"host": a.host, "port": a.port, "backend": a.backend, "policy": a.policy,
                                         "lead": a.lead, "seed": a.seed, "speed": a.speed, "size": a.size,
                                         "argv": sys.argv[1:], **ctrl_info}) if a.log else None
    if a.speed is not None or a.size is not None:
        speed = a.speed if a.speed is not None else DEFAULT_SPEED
        size = a.size if a.size is not None else DEFAULT_SIZE
        backend.send_config(speed, size)
        if logger:
            logger.log_command(now_us(), "C", speed, size)
    if not a.no_gc_freeze:
        gc.collect()
        gc.freeze()  # everything built so far is permanent: keep it out of every later GC pass

    clock_us = None if a.command_clock is None else max(1, round(a.command_clock * 1000))
    send_times: deque[int] = deque(maxlen=200_000)
    t0 = time.perf_counter()
    t_end_us = now_us() + round(a.seconds * 1e6)
    n = 0
    late_ticks = 0
    t_first = None
    last_obs: Observation | None = None
    t_next = now_us() + (clock_us or 0)

    def try_send(t_us: int) -> None:
        nonlocal n
        if last_obs is None:
            return
        if driver is not None:
            xy = driver.command(t_us)
            if xy is None:
                return
        else:
            xy = policy(last_obs)
        x, y = backend.send_position(*xy)
        n += 1
        send_times.append(t_us)
        if driver is not None:
            driver.sent(t_us, x, y)
        if logger:
            logger.log_command(t_us, "P", x, y)

    try:
        while True:
            now = now_us()
            if now >= t_end_us:
                break
            if a.backend == "replay" and backend.exhausted:
                break
            timeout = a.recv_timeout
            if clock_us is not None:
                timeout = min(timeout, max(0, t_next - now) / 1e6)
            r = backend.recv_latest(timeout)
            now = now_us()
            if r is not None:
                t_arr, obs = r
                t_first = t_first if t_first is not None else t_arr
                last_obs = obs
                if logger:
                    logger.log_packet(t_arr, obs)
                if driver is not None:
                    if a.obs_mode == "auto":
                        driver.set_obs_mode(backend.obs_mode)
                    driver.observe(t_arr, obs)
            if clock_us is None:
                if r is not None:
                    try_send(now)
            elif now >= t_next:
                try_send(now)
                t_next += clock_us
                if t_next <= now:  # we are late by a whole tick (stall): resynchronise instead of bursting
                    late_ticks += 1
                    t_next = now + clock_us
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = time.perf_counter() - t0
        st = backend.stats()
        st["obs_mode"] = backend.obs_mode
        st["commands"] = n
        st["late_ticks"] = late_ticks
        st["elapsed_s"] = round(elapsed, 3)
        st["packet_rate_hz"] = round(st["packets"] / elapsed, 1) if elapsed > 0 else None
        st["command_clock_ms"] = a.command_clock
        if len(send_times) > 2:
            d = np.diff(np.asarray(send_times, np.int64)) / 1000.0
            st["send_interval_ms"] = {"p50": round(float(np.percentile(d, 50)), 3),
                                      "p95": round(float(np.percentile(d, 95)), 3),
                                      "max": round(float(d.max()), 3), "mean": round(float(d.mean()), 3)}
        if driver is not None:
            st["controller"] = driver.summary()
        if logger:
            logger.set_meta(obs_mode=backend.obs_mode, stats=st)
            logger.close()
            print(f"log written to {logger.out_dir}")
        backend.close()
        if stub is not None:
            st["stub_server"] = stub.stats.as_dict()
            tw = getattr(stub.twin, "twin", stub.twin)  # SingleTwin wraps a VecTwin
            if hasattr(tw, "error_pct"):
                e = tw.error_pct()
                st["stub_error_pct_current_path"] = round(float(np.asarray(e).ravel()[0]), 3)
            stub.stop()
        _print_summary(st)
        if not a.quiet:
            print(json.dumps(st, indent=2, default=str))
    return st


def _print_summary(st: dict) -> None:
    ia = st.get("inter_arrival_us") or {}
    print(f"packets {st['packets']} in {st['elapsed_s']:.2f} s → {st['packet_rate_hz']} Hz; skipped {st['skipped']}; "
          f"commands {st['commands']}; obs_mode {st['obs_mode']}; reconnects {st['reconnects']}; "
          f"late ticks {st['late_ticks']}")
    if ia.get("p50") is not None:
        print(f"inter-arrival µs: p50 {ia['p50']:.0f}  p95 {ia['p95']:.0f}  p99 {ia['p99']:.0f}  max {ia['max']}")
    si = st.get("send_interval_ms")
    if si:
        print(f"send interval ms: p50 {si['p50']}  p95 {si['p95']}  max {si['max']}")
    c = st.get("controller")
    if not c:
        return
    p = c["paths"]
    print(f"controller {c['controller']}: withheld {c['withheld']} sends (in-flight from {c['inflight_source']}), "
          f"obs_mode {c['obs_mode_used']} ({c['obs_mode_switches']} switches)")
    ff = p["flagged_fraction"]
    print(f"Error % proxy: flagged packets {100 * ff:.2f} % overall; {p['n_paths']} completed paths "
          f"({p['n_junction_events']} junction events, {p['n_jump_events']} jumps)"
          + (f": mean {p['mean_error_pct']:.2f} %, p95 {p['p95_error_pct']:.2f} %, pass {100 * p['pass_rate']:.0f} %"
             if p["n_paths"] else "")
          + (f"; current path {p['current_path_error_pct']:.2f} %" if p["current_path_error_pct"] is not None else ""))
    if p["n_paths"]:
        shown = p["path_error_pct"][:24]
        print("  per path %: " + " ".join(f"{e:.1f}" for e in shown) + (" …" if p["n_paths"] > 24 else ""))
    if "stub_error_pct_current_path" in st:
        print(f"stub twin ground truth, current path: {st['stub_error_pct_current_path']:.2f} %")
    lat = c.get("policy_latency_us")
    if lat:
        cu, ou = lat["command_us"], lat["observe_us"]
        if cu.get("n"):
            print(f"  policy latency µs: command p50 {cu['p50']} p99 {cu['p99']} max {cu['max']} (n {cu['n']}); "
                  f"observe p50 {ou.get('p50')} p99 {ou.get('p99')}")
            sg = lat.get("stages_us") or {}
            if sg:
                print("    stages p50/p99 µs: " + ", ".join(f"{k} {v.get('p50')}/{v.get('p99')}" for k, v in sg.items()))
    dm = c["diagnostics_mean"]
    keys = [k for k in ("d_hat_ms", "d_sigma_ms", "inflight", "tick_ms_hat", "refresh_ms_hat", "n_hat", "horizon_ms",
                        "n_junctions", "sigma_x", "sigma_y", "p_inside", "n_delay_samples", "abs_a") if k in dm]
    print("  mean diagnostics: " + ", ".join(f"{k}={dm[k]:g}" for k in keys)
          + (f" (+{len(dm) - len(keys)} more in the JSON)" if len(dm) > len(keys) else ""))


def main(argv: list[str] | None = None) -> int:
    enable_high_res_timer()  # Windows: the 5.5 ms command clock needs 1 ms timer resolution
    tune_process()  # Windows: optional priority / affinity from CHASE_PRIORITY / CHASE_AFFINITY
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
