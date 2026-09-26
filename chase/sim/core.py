"""SIM-5 — VecTwin: a vectorised, continuous-time replica of the Chase-the-Dot app (re/SPEC.md §0–§5).

B independent app instances are advanced in lock-step on a microsecond clock.  Each instance has three
independent event sources, mirroring the app's loops:

* **UI tick** (L2): green step + scoring; period ``ui_tick`` + Gaussian jitter, rare stalls.
* **TX** (L4): one 20-byte packet per iteration; the packet carries the *previous* green snapshot
  (snapshot refreshed every ``tx_snapshot_refresh`` ms, checked at TX iterations) and the *fresh* flags.
* **RX** (L3): one command per iteration, ``rx_apply_floor`` ms between applications, blocking header read
  with an ``rx_idle_timeout`` idle event (optional jump of blue to (0,0)).

:meth:`VecTwin.next_packet` advances every env to its next packet *arrival at the client* (TX time + one-way
network delay), processing every UI/RX/TX event in between in time order (ties: UI < RX < TX).  Commands are
scheduled with :meth:`VecTwin.send_command` / :meth:`VecTwin.send_config`; they arrive at the app after a
one-way network delay and are applied by the RX loop.  All randomness comes from one ``numpy`` Generator, so
a run is reproducible from ``(spec, profile, seed)`` and the caller's command stream.

Numbers come from ``configs/spec.yaml`` (``spec``) and ``configs/sim_profiles.yaml`` (``profile``); nothing
from the SPEC is hard-coded here.  See ``NOTES_core.md`` for design notes and deviations.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from chase.sim import bounds, path
from chase.sim.timing import TimingParams, sample_timing, timing_to_arrays

MS = 1000  # µs per ms
T_INF = np.int64(np.iinfo(np.int64).max // 4)

# applied_log record: idx = index of the green displayed when the command took effect (idx of the next tick - 1,
# or the last point of the previous pass at a junction), ticks = UI ticks since path start at that moment.
APPLIED_DTYPE = np.dtype(
    [("env", np.int32), ("seq", np.int64), ("kind", np.int8), ("path_id", np.int64), ("idx", np.int32),
     ("ticks", np.int64), ("t_apply_us", np.int64)]
)
KIND_P, KIND_C = 0, 1


@dataclass
class Packet:
    """One observation packet per env (arrays of length B)."""
    t_us: np.ndarray   # int64, arrival time at the client
    gx: np.ndarray     # int32, reported (stale) green x
    gy: np.ndarray     # int32
    f8: np.ndarray     # int32, bytes 8-11: |gx - bx| or bx (per obs_abs_diff)
    f9: np.ndarray     # int32, bytes 12-15: |by - gy| or by
    ex: np.ndarray     # bool, fresh flag x
    ey: np.ndarray     # bool


def spec_values(section: dict) -> dict:
    """``{key: {value, tag, ...}}`` -> ``{key: value}`` (plain entries pass through)."""
    return {k: (v["value"] if isinstance(v, dict) and "value" in v else v) for k, v in section.items()}


def load_spec(p: str | Path = "configs/spec.yaml") -> dict:
    with open(p) as f:
        return yaml.safe_load(f)


def _as_b(v, B: int, dtype) -> np.ndarray:
    return np.broadcast_to(np.asarray(v, dtype=dtype), (B,)).copy()


class VecTwin:
    """B vectorised app instances.  See the module docstring and ``chase/sim/INTERFACES.md``."""

    def __init__(self, B: int, spec: dict, profile: dict, seed: int, speed=None, size=None,
                 mode: str = "testing", seeds_file: str | Path | None = None,
                 cmd_queue_cap: int = 256, pkt_queue_cap: int = 128) -> None:
        if mode not in ("testing", "learning"):
            raise ValueError("mode must be 'testing' or 'learning'")
        self.B = int(B)
        self.spec = spec
        self.profile = dict(profile)
        self.seed = int(seed)
        self.mode = mode
        self.learning = np.full(B, mode == "learning")
        self.geom = spec_values(spec["geometry"])
        self.scoring = spec_values(spec["scoring"])
        self.pathc = spec_values(spec["path"])
        self.sb = int(self.geom["blue_size"])
        self.inset = int(self.geom["clamp_margin"])
        self.speed_lo, self.speed_hi = (int(v) for v in self.pathc["speed_range"])
        self.size_lo, self.size_hi = (float(v) for v in self.pathc["size_range"])
        self._speed_arg, self._size_arg = speed, size
        self.seed_points = None if seeds_file is None else np.asarray(path.load_seed_file(seeds_file), np.int32)
        self.CQ = int(cmd_queue_cap)
        self.PQ = int(pkt_queue_cap)
        self.rng = np.random.default_rng(self.seed)
        self._alloc()
        self.reset()

    # ------------------------------------------------------------------ allocation / reset
    def _alloc(self) -> None:
        B, i64, i32 = self.B, np.int64, np.int32
        def z64():
            return np.zeros(B, i64)

        self.t_now = z64()
        self.timing: list[TimingParams] = [None] * B  # type: ignore[list-item]
        self.tp: dict[str, np.ndarray] = {}
        self.pane_w = np.zeros(B, i32)
        self.pane_h = np.zeros(B, i32)
        self.box_lo = np.zeros((B, 2), i32)
        self.box_hi = np.zeros((B, 2), i32)  # NI In Range and Coerce coerces to the limit itself (inclusive)
        self.cmd_box_hi = np.zeros((B, 2), i32)  # command clamp (== box_hi unless a tighter one is set)
        self.speed = np.zeros(B, i32)
        self.size_pct = np.zeros(B, np.float64)
        self.sg = np.zeros(B, i32)
        self.T = np.zeros(B, np.float64)
        self.n = np.zeros(B, i32)
        self.n_next = np.zeros(B, i32)
        lmax = 3 * self.speed_hi - 1
        if self.seed_points is not None:
            lmax = max(lmax, (len(self.seed_points) - 1) * self.speed_hi - 1)
        self.paths = np.zeros((B, lmax, 2), np.float64)
        self.plen = np.zeros(B, i32)
        self.idx = np.zeros(B, i32)
        self.fwd = np.ones(B, bool)
        self.path_id = z64()
        self.last_pos = np.zeros((B, 2), i32)
        self.green_pos = np.zeros((B, 2), i32)
        self.blue_pos = np.zeros((B, 2), i32)
        self.ex = np.zeros(B, bool)
        self.ey = np.zeros(B, bool)
        self.err_cnt = z64()
        self.ticks = z64()
        self.junction = np.zeros(B, bool)
        self._first_pending = np.zeros(B, bool)
        # clocks
        self.t_ui = z64()
        self.t_tx = z64()
        self.t_rx_free = z64()
        self.t_snap_last = z64()
        self.t_snap_prev = z64()
        self.snap_cur = np.zeros((B, 2), i32)
        self.snap_prev = np.zeros((B, 2), i32)
        self.t_tx_last = z64()
        self.last_pkt = np.zeros((B, 4), i32)
        self.last_pkt_flags = np.zeros((B, 2), bool)
        # command queue (ring buffer, FIFO in arrival order)
        C = self.CQ
        self.cq_kind = np.zeros((B, C), np.int8)
        self.cq_a = np.zeros((B, C), np.float64)
        self.cq_b = np.zeros((B, C), np.float64)
        self.cq_t = np.zeros((B, C), i64)
        self.cq_seq = np.zeros((B, C), i64)
        self.cq_head = np.zeros(B, i64)
        self.cq_count = np.zeros(B, i64)
        self.cmd_last_arr = z64()
        self.seq_counter = z64()
        # in-flight packets (ring buffer)
        P = self.PQ
        self.pq_t = np.zeros((B, P), i64)
        self.pq_f = np.zeros((B, P, 4), i32)
        self.pq_e = np.zeros((B, P, 2), bool)
        self.pq_head = np.zeros(B, i64)
        self.pq_count = np.zeros(B, i64)
        self.pkt_last_arr = z64()
        # counters
        self.n_stalls = z64()
        self.n_ticks_total = z64()
        self.n_pkts_sent = z64()
        self.n_pkts_dropped = z64()
        self.n_pkts_dup = z64()
        self.n_pkts_overflow = z64()
        self.n_cmds_dropped = z64()
        self.n_cmds_overflow = z64()
        self.n_idle_events = z64()
        self.applied_log: list[np.ndarray] = []
        self.path_rngs: list[np.random.Generator] = [None] * B  # type: ignore[list-item]
        self.path_params: list = [None] * B
        self._ar = np.arange(B)

    def reset(self, mask=None) -> None:
        """New episode(s): resample timing params, geometry, speed/size, path; clocks to t=0."""
        e = self._ar if mask is None else np.flatnonzero(np.asarray(mask, bool))
        if e.size == 0:
            return
        rng = self.rng
        tps = [sample_timing(rng, self.profile) for _ in e]
        for b, tp in zip(e, tps):
            self.timing[b] = tp
        self.tp = timing_to_arrays(self.timing)
        # geometry
        g = self.geom
        if self.profile.get("pane_random", False):
            wr = self.spec["geometry"]["pane_w"]["range"]
            hr = self.spec["geometry"]["pane_h"]["range"]
            self.pane_w[e] = rng.integers(wr[0], wr[1] + 1, size=e.size)
            self.pane_h[e] = rng.integers(hr[0], hr[1] + 1, size=e.size)
        else:
            self.pane_w[e] = int(g["pane_w"])
            self.pane_h[e] = int(g["pane_h"])
        self.box_lo[e] = self.inset
        self.box_hi[e, 0] = self.pane_w[e] - self.inset
        self.box_hi[e, 1] = self.pane_h[e] - self.inset
        self.cmd_box_hi[e] = self.box_hi[e]
        for b in e:
            self.path_params[b] = path.PathParams.from_spec(self.spec, int(self.pane_w[b]), int(self.pane_h[b]))
            self.path_rngs[b] = np.random.default_rng(int(rng.integers(0, 2**62)))
        # speed / size
        if self._speed_arg is None:
            self.speed[e] = rng.integers(self.speed_lo, self.speed_hi + 1, size=e.size)
        else:
            self.speed[e] = _as_b(self._speed_arg, self.B, np.int32)[e]
        if self._size_arg is None:
            self.size_pct[e] = rng.uniform(self.size_lo, self.size_hi, size=e.size)
        else:
            self.size_pct[e] = _as_b(self._size_arg, self.B, np.float64)[e]
        self.n[e] = self.speed[e]
        self.n_next[e] = self.speed[e]
        self._update_tolerance(e)
        # dots and counters
        self.t_now[e] = 0
        self.last_pos[e] = 0
        self.green_pos[e] = 0
        self.blue_pos[e] = 0
        self.ex[e] = False
        self.ey[e] = False
        self.err_cnt[e] = 0
        self.ticks[e] = 0
        self.path_id[e] = 0
        self.junction[e] = False
        self._first_pending[e] = True
        for b in e:
            self._new_path(int(b), first=True)
        # clocks: random phase in [0, period) unless fixed_phase
        tp = self.tp
        n = e.size
        if self.profile.get("fixed_phase", False):
            ph_ui = ph_tx = ph_rx = np.zeros(n)
        else:
            ph_ui = rng.random(n) * tp["ui_tick"][e] * MS
            ph_tx = rng.random(n) * tp["tx_period"][e] * MS
            ph_rx = rng.random(n) * tp["rx_apply_floor"][e] * MS
        self.t_ui[e] = (ph_ui + tp["ui_tick"][e] * MS).astype(np.int64)
        self.t_tx[e] = (ph_tx + tp["tx_period"][e] * MS).astype(np.int64)
        self.t_rx_free[e] = ph_rx.astype(np.int64)
        self.t_snap_last[e] = 0
        self.t_snap_prev[e] = 0
        self.snap_cur[e] = 0
        self.snap_prev[e] = 0
        self.t_tx_last[e] = 0
        self.last_pkt[e] = 0
        self.last_pkt_flags[e] = False
        self.cq_head[e] = 0
        self.cq_count[e] = 0
        self.cmd_last_arr[e] = 0
        self.seq_counter[e] = 0
        self.pq_head[e] = 0
        self.pq_count[e] = 0
        self.pkt_last_arr[e] = 0
        for c in (self.n_stalls, self.n_ticks_total, self.n_pkts_sent, self.n_pkts_dropped, self.n_pkts_dup,
                  self.n_pkts_overflow, self.n_cmds_dropped, self.n_cmds_overflow, self.n_idle_events):
            c[e] = 0

    def _update_tolerance(self, e) -> None:
        self.sg[e] = np.asarray(bounds.green_size(self.size_pct[e]), np.int32)
        self.T[e] = bounds.tolerance(self.speed[e].astype(np.float64), self.size_pct[e], self.scoring)

    def _new_path(self, b: int, first: bool = False) -> None:
        """Per-env (Python) path regeneration: graph_compute in SPEC §2."""
        n = int(self.n_next[b])
        self.n[b] = n
        if first and self.learning[b] and self.seed_points is not None:
            pth = path.path_from_seeds(self.seed_points, n, self.path_params[b]).path
        else:
            last = (int(self.last_pos[b, 0]), int(self.last_pos[b, 1]))
            pth = path.generate_path(self.path_rngs[b], last, n, self.path_params[b])
        pth = np.asarray(pth, np.float64)
        L = pth.shape[0]
        if L > self.paths.shape[1]:
            self.paths = np.pad(self.paths, ((0, 0), (0, L - self.paths.shape[1]), (0, 0)))
        self.paths[b, :L] = pth
        self.plen[b] = L
        self.idx[b] = 1
        self.fwd[b] = True

    # ------------------------------------------------------------------ helpers
    def _net_delay_us(self, e) -> np.ndarray:
        med = self.tp["net_one_way_median"][e] * MS
        sig = self.tp["net_one_way_log_sigma"][e]
        return (med * np.exp(sig * self.rng.normal(size=e.size))).astype(np.int64)

    def client_delay_us(self, mask=None) -> np.ndarray:
        """Client compute delay (+ rare spikes) per env, µs int64.  ``send_command`` does NOT add it: the caller
        passes ``t_send_us = packet.t_us + client_delay_us()`` (or its own measured compute time)."""
        e = self._ar if mask is None else np.flatnonzero(np.asarray(mask, bool))
        out = np.zeros(self.B, np.int64)
        d = self.tp["client_compute"][e] * MS
        spike = self.rng.random(e.size) < self.tp["client_spike_prob"][e]
        d = d + np.where(spike, self.tp["client_spike_ms"][e] * MS, 0.0)
        out[e] = d.astype(np.int64)
        return out

    def _cq_push(self, e, kind: int, a, b, t_arr, seq) -> None:
        if e.size == 0:
            return
        full = self.cq_count[e] >= self.CQ
        if full.any():  # drop the oldest (see NOTES: the real socket buffer would delay it further instead)
            f = e[full]
            self.cq_head[f] = (self.cq_head[f] + 1) % self.CQ
            self.cq_count[f] -= 1
            self.n_cmds_overflow[f] += 1
        slot = (self.cq_head[e] + self.cq_count[e]) % self.CQ
        self.cq_kind[e, slot] = kind
        self.cq_a[e, slot] = a
        self.cq_b[e, slot] = b
        self.cq_t[e, slot] = t_arr
        self.cq_seq[e, slot] = seq
        self.cq_count[e] += 1
        self.cmd_last_arr[e] = t_arr

    def _send(self, kind: int, a, b, t_send_us, mask):
        e = self._ar if mask is None else np.flatnonzero(np.asarray(mask, bool))
        seq_out = np.full(self.B, -1, np.int64)
        if e.size == 0:
            return seq_out
        a = _as_b(a, self.B, np.float64)[e]
        b = _as_b(b, self.B, np.float64)[e]
        t_send = _as_b(t_send_us, self.B, np.int64)[e]
        t_arr = t_send + self._net_delay_us(e)
        t_arr = np.maximum(t_arr, np.maximum(self.t_now[e], self.cmd_last_arr[e]) + 1)
        seq = self.seq_counter[e].copy()
        self.seq_counter[e] += 1
        seq_out[e] = seq
        keep = self.rng.random(e.size) >= self.tp["cmd_drop_p"][e]
        self.n_cmds_dropped[e[~keep]] += 1
        self._cq_push(e[keep], kind, a[keep], b[keep], t_arr[keep], seq[keep])
        return seq_out

    def send_command(self, x, y, t_send_us, mask=None) -> np.ndarray:
        """'P' command sent by the client at ``t_send_us`` (µs, must already include the client compute time).
        Arrives after a one-way network delay, applied by the RX loop (clamped to the inset box).  Returns the
        per-env sequence number (-1 where masked out) that ``applied_log`` refers to."""
        return self._send(KIND_P, x, y, t_send_us, mask)

    def send_config(self, speed, size, t_send_us, mask=None) -> np.ndarray:
        """'C' command: speed (i32, clipped to the spec range) and size % (f64, clipped)."""
        return self._send(KIND_C, speed, size, t_send_us, mask)

    def drain_applied_log(self) -> np.ndarray:
        """Return (and clear) the structured log of applied commands (APPLIED_DTYPE: env, seq, kind, path_id,
        idx, ticks, t_apply_us)."""
        if not self.applied_log:
            return np.zeros(0, APPLIED_DTYPE)
        out = np.concatenate(self.applied_log)
        self.applied_log.clear()
        return out

    # ------------------------------------------------------------------ event handlers
    def _schedule_ui(self, e, periods) -> None:
        n = e.size
        period = self.tp["ui_tick"][e] * MS
        dt = periods * period + self.rng.normal(size=n) * self.tp["ui_jitter_sigma"][e] * MS
        dt = np.maximum(dt, 0.5 * period)
        stall = self.rng.random(n) < self.tp["stall_prob"][e]
        if stall.any():
            s = e[stall]
            dt[stall] += self.rng.uniform(self.tp["stall_min"][s], self.tp["stall_max"][s]) * MS
            self.n_stalls[s] += 1
        self.t_ui[e] += dt.astype(np.int64)

    def _ui_tick(self, e) -> None:
        """One UI tick (SPEC §2 animation + §3 scoring) for the envs in ``e``."""
        idx = self.idx[e]
        fwd = self.fwd[e]
        last = self.plen[e] - 1
        end_f = np.where(self.tp["end_test_strict"][e], idx > last, idx >= last)
        end = np.where(fwd, end_f, idx <= 0)
        nrm = e[~end]
        en = e[end]
        if nrm.size:
            i = self.idx[nrm]
            pos = np.asarray(path.round_half_even(self.paths[nrm, i]), np.int32)
            pos = np.minimum(np.maximum(pos, self.box_lo[nrm]), self.box_hi[nrm])
            self.green_pos[nrm] = pos
            self.last_pos[nrm] = pos
            self.idx[nrm] = i + np.where(self.fwd[nrm], 1, -1).astype(np.int32)
            self.ticks[nrm] += 1
            self.n_ticks_total[nrm] += 1
            # scoring with the fresh blue position; strictness per env
            blue = self.blue_pos[nrm]
            sg = self.sg[nrm]
            T = self.T[nrm]
            strict = self.tp["strict_cmp"][nrm]
            ex = np.empty(nrm.size, bool)
            ey = np.empty(nrm.size, bool)
            for sv in (True, False):
                m = strict == sv
                if m.any():
                    fx, fy = bounds.flags(pos[m], blue[m], sg[m], self.sb, T[m], sv)
                    ex[m] = np.asarray(fx, bool).reshape(-1)
                    ey[m] = np.asarray(fy, bool).reshape(-1)
            self.ex[nrm] = ex
            self.ey[nrm] = ey
            self.err_cnt[nrm] += (ex | ey)
            self.junction[nrm] = self._first_pending[nrm]
            self._first_pending[nrm] = False
            self._schedule_ui(nrm, 1.0)
        if en.size:
            # end-of-path tick: nothing drawn, counters reset (SPEC §2/§3)
            self.err_cnt[en] = 0
            self.ticks[en] = 0
            self.path_id[en] += 1
            self.junction[en] = False
            self._first_pending[en] = True
            learn = en[self.learning[en]]
            test = en[~self.learning[en]]
            if learn.size:  # ping-pong on the same path; clip the (possibly out-of-range) index
                self.fwd[learn] = ~self.fwd[learn]
                self.idx[learn] = np.clip(self.idx[learn], 0, self.plen[learn] - 1)
                self._schedule_ui(learn, 1.0)
            if test.size:
                for b in test:
                    self._new_path(int(b))
                self._schedule_ui(test, self.tp["junction_extra_ticks"][test].astype(np.float64))

    def _rx_event_time(self) -> tuple[np.ndarray, np.ndarray]:
        """(t_event, is_apply) per env: next command application or idle-timeout event of the RX loop."""
        head_t = self.cq_t[self._ar, self.cq_head]
        has = self.cq_count > 0
        deadline = self.t_rx_free + (self.tp["rx_idle_timeout"] * MS).astype(np.int64)
        is_apply = has & (head_t < deadline)
        t = np.where(is_apply, np.maximum(self.t_rx_free, head_t), deadline)
        return t, is_apply

    def _rx_step(self, e, is_apply) -> None:
        floor = (self.tp["rx_apply_floor"][e] * MS).astype(np.int64)
        ap = is_apply[e]
        a_e = e[ap]
        o_e = e[~ap]
        if a_e.size:
            slot = self.cq_head[a_e]
            kind = self.cq_kind[a_e, slot]
            av = self.cq_a[a_e, slot]
            bv = self.cq_b[a_e, slot]
            t_apply = np.maximum(self.t_rx_free[a_e], self.cq_t[a_e, slot])
            isp = kind == KIND_P
            pe = a_e[isp]
            if pe.size:
                xy = np.stack([av[isp], bv[isp]], axis=1).astype(np.int64)
                xy = np.minimum(np.maximum(xy, self.box_lo[pe]), self.cmd_box_hi[pe])
                self.blue_pos[pe] = xy.astype(np.int32)
            ce = a_e[~isp]
            if ce.size:
                self.speed[ce] = np.clip(av[~isp].astype(np.int64), self.speed_lo, self.speed_hi).astype(np.int32)
                self.size_pct[ce] = np.clip(bv[~isp], self.size_lo, self.size_hi)
                self._update_tolerance(ce)
                regen = self.tp["tcp_speed_regenerates"][ce]
                self.n_next[ce[regen]] = self.speed[ce[regen]]
            log = np.empty(a_e.size, APPLIED_DTYPE)
            log["env"] = a_e
            log["seq"] = self.cq_seq[a_e, slot]
            log["kind"] = kind
            log["path_id"] = self.path_id[a_e]
            log["idx"] = self.idx[a_e] - np.where(self.fwd[a_e], 1, -1)
            log["ticks"] = self.ticks[a_e]
            log["t_apply_us"] = t_apply
            self.applied_log.append(log)
            self.cq_head[a_e] = (slot + 1) % self.CQ
            self.cq_count[a_e] -= 1
            self.t_rx_free[a_e] = t_apply + floor[ap]
        if o_e.size:
            idle = (self.tp["rx_idle_timeout"][o_e] * MS).astype(np.int64)
            jump = o_e[self.tp["rx_idle_jump"][o_e]]
            self.blue_pos[jump] = 0
            self.n_idle_events[o_e] += 1
            self.t_rx_free[o_e] = self.t_rx_free[o_e] + idle + floor[~ap]

    def _pq_push(self, e, t_arr, fields, flags) -> None:
        if e.size == 0:
            return
        ok = self.pq_count[e] < self.PQ
        self.n_pkts_overflow[e[~ok]] += 1
        e, t_arr, fields, flags = e[ok], t_arr[ok], fields[ok], flags[ok]
        slot = (self.pq_head[e] + self.pq_count[e]) % self.PQ
        self.pq_t[e, slot] = t_arr
        self.pq_f[e, slot] = fields
        self.pq_e[e, slot] = flags
        self.pq_count[e] += 1
        self.pkt_last_arr[e] = t_arr

    def _tx_step(self, e) -> None:
        """One TX iteration (SPEC §5): snapshot refresh check, build the packet, deliver after the net delay."""
        t = self.t_tx[e]
        tp = self.tp
        refresh = (t - self.t_snap_last[e]) >= (tp["tx_snapshot_refresh"][e] * MS).astype(np.int64)
        r = e[refresh]
        if r.size:
            self.snap_prev[r] = self.snap_cur[r]
            self.t_snap_prev[r] = self.t_snap_last[r]
            self.snap_cur[r] = self.green_pos[r]
            self.t_snap_last[r] = t[refresh]
        g = self.snap_prev[e]
        sig = tp["obs_noise_sigma"][e]
        if np.any(sig > 0):
            g = g + np.rint(self.rng.normal(size=(e.size, 2)) * sig[:, None]).astype(np.int32)
        b = self.blue_pos[e]
        d = np.abs(g - b)
        f = np.where(tp["obs_abs_diff"][e][:, None], d, b)
        fields = np.concatenate([g, f], axis=1).astype(np.int32)
        flags = np.stack([self.ex[e], self.ey[e]], axis=1)
        self.last_pkt[e] = fields
        self.last_pkt_flags[e] = flags
        self.t_tx_last[e] = t
        self.n_pkts_sent[e] += 1
        # delivery
        u = self.rng.random(e.size)
        keep = u >= tp["obs_drop_p"][e]
        self.n_pkts_dropped[e[~keep]] += 1
        t_arr = np.maximum(t + self._net_delay_us(e), self.pkt_last_arr[e] + 1)
        self._pq_push(e[keep], t_arr[keep], fields[keep], flags[keep])
        dup = keep & (self.rng.random(e.size) < tp["obs_dup_p"][e])
        if dup.any():
            de = e[dup]
            self.n_pkts_dup[de] += 1
            t2 = np.maximum(t_arr[dup] + self._net_delay_us(de), self.pkt_last_arr[de] + 1)
            self._pq_push(de, t2, fields[dup], flags[dup])
        # next TX iteration
        period = tp["tx_period"][e] * MS
        dt = np.maximum(period + self.rng.normal(size=e.size) * tp["tx_jitter_sigma"][e] * MS, 0.5 * period)
        self.t_tx[e] = t + dt.astype(np.int64)

    # ------------------------------------------------------------------ event loop
    def _advance(self, until_packet: bool, t_limit=None, max_iter: int = 1_000_000) -> None:
        """Process events in time order.  ``until_packet``: per env until an in-flight packet is the next event
        (strict ``<`` on its arrival time).  Otherwise process all events with ``t <= t_limit`` (per env)."""
        ar = self._ar
        for _ in range(max_iter):
            if until_packet:
                target = np.where(self.pq_count > 0, self.pq_t[ar, self.pq_head], T_INF)
            else:
                target = t_limit
            t_rx, is_apply = self._rx_event_time()
            t_ev = np.minimum(np.minimum(self.t_ui, t_rx), self.t_tx)
            act = (t_ev < target) if until_packet else (t_ev <= target)
            if not act.any():
                return
            e = np.flatnonzero(act)
            te = t_ev[e]
            is_ui = self.t_ui[e] == te
            is_rx = ~is_ui & (t_rx[e] == te)
            is_tx = ~is_ui & ~is_rx
            if is_ui.any():
                self._ui_tick(e[is_ui])
            if is_rx.any():
                self._rx_step(e[is_rx], is_apply)
            if is_tx.any():
                self._tx_step(e[is_tx])
        raise RuntimeError("VecTwin._advance: event loop did not converge (obs_drop_p == 1?)")

    def next_packet(self) -> Packet:
        """Advance every env to its next packet arrival at the client and return that packet batch."""
        self._advance(until_packet=True)
        ar = self._ar
        slot = self.pq_head
        t = self.pq_t[ar, slot].copy()
        f = self.pq_f[ar, slot].copy()
        fl = self.pq_e[ar, slot].copy()
        self.pq_head = (slot + 1) % self.PQ
        self.pq_count -= 1
        self.t_now = t
        return Packet(t, f[:, 0], f[:, 1], f[:, 2], f[:, 3], fl[:, 0], fl[:, 1])

    def advance_to(self, t_us) -> None:
        """Process every event with time <= t_us (per env); in-flight packets are left in the queue."""
        t = _as_b(t_us, self.B, np.int64)
        self._advance(until_packet=False, t_limit=t)
        self.t_now = np.maximum(self.t_now, t)

    # ------------------------------------------------------------------ ground truth
    def error_pct(self) -> np.ndarray:
        """Error % of the current path as the app displays it (0 before the first scored tick)."""
        return 100.0 * self.err_cnt / np.maximum(self.ticks, 1)

    def green_at(self, t_us) -> np.ndarray:
        """Green top-left the UI loop will show at time t_us (>= t_now), from the scheduled next tick and the
        nominal period (jitter/stalls beyond the next tick unknown).  Beyond the current path's end the last
        point is held (the next random path is unknown)."""
        t = _as_b(t_us, self.B, np.int64)
        period = (self.tp["ui_tick"] * MS).astype(np.int64)
        k = np.where(t >= self.t_ui, 1 + (t - self.t_ui) // period, 0)
        step = np.where(self.fwd, 1, -1)
        i = np.clip(self.idx + step * (k - 1), 0, self.plen - 1)
        pos = np.asarray(path.round_half_even(self.paths[self._ar, i]), np.int32)
        pos = np.minimum(np.maximum(pos, self.box_lo), self.box_hi)
        return np.where((k > 0)[:, None], pos, self.green_pos)

    def oracle_target(self, t_us) -> np.ndarray:
        """Blue top-left that is exactly on target at time t_us: green_at(t) + sg - sb (SPEC §3)."""
        return (self.green_at(t_us) + (self.sg - self.sb)[:, None]).astype(np.int32)


class SingleTwin:
    """B=1 adapter implementing ``TwinLike`` for the real-time stub server (SIM-6).

    The server owns real time and the real socket: it calls ``advance_to(t)`` with its clock, sends
    ``packet_fields()`` at ``next_tx_time_us`` and forwards received commands with ``apply_command`` /
    ``apply_config`` (they enter the app's RX loop at the current twin time; no simulated network delay)."""

    def __init__(self, spec: dict, profile: dict, seed: int, speed=None, size=None, mode: str = "testing",
                 seeds_file=None, clamp_hi=None) -> None:
        self.twin = VecTwin(1, spec, profile, seed, speed=speed, size=size, mode=mode, seeds_file=seeds_file)
        self._t = np.int64(0)
        if clamp_hi is not None:  # optional tighter command clamp (the real app's box is fixed per launch)
            self.set_clamp_hi(clamp_hi)

    def set_clamp_hi(self, clamp_hi) -> None:
        """Clamp COMMANDED blue positions to x <= clamp_hi[0], y <= clamp_hi[1] (None keeps an axis); the green
        still roams the whole pane (like the real app, whose command box is fixed per launch)."""
        tw = self.twin
        for a in (0, 1):
            if clamp_hi[a] is not None:
                tw.cmd_box_hi[0, a] = min(int(tw.box_hi[0, a]), int(clamp_hi[a]))

    def in_box(self, x: int, y: int) -> bool:
        """Would the RX loop apply (x, y) unclamped?"""
        lo, hi = self.twin.box_lo[0], self.twin.cmd_box_hi[0]
        return bool(lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1])

    @property
    def t_now_us(self) -> int:
        return int(self._t)

    def advance_to(self, t_us: int) -> None:
        tw = self.twin
        t = np.int64(t_us)
        if t < self._t:
            return
        tw._advance(until_packet=False, t_limit=np.array([t], np.int64))
        tw.pq_count[:] = 0  # packets are sent by the server itself; nothing is "in flight"
        tw.t_now[:] = t
        self._t = t

    def _enqueue(self, kind: int, a: float, b: float) -> None:
        tw = self.twin
        e = np.array([0])
        t_arr = np.maximum(self._t, tw.cmd_last_arr[0] + 1)
        seq = tw.seq_counter[e].copy()
        tw.seq_counter[e] += 1
        tw._cq_push(e, kind, np.array([a], np.float64), np.array([b], np.float64), np.array([t_arr]), seq)

    def apply_command(self, x: int, y: int) -> None:
        self._enqueue(KIND_P, float(x), float(y))

    def apply_config(self, speed: int, size: float) -> None:
        self._enqueue(KIND_C, float(speed), float(size))

    def packet_fields(self) -> tuple[int, int, int, int, bool, bool]:
        """Fields of the packet built at the most recent TX event (call after advance_to(next_tx_time_us))."""
        tw = self.twin
        f = tw.last_pkt[0]
        fl = tw.last_pkt_flags[0]
        return int(f[0]), int(f[1]), int(f[2]), int(f[3]), bool(fl[0]), bool(fl[1])

    @property
    def next_tx_time_us(self) -> int:
        return int(self.twin.t_tx[0])
