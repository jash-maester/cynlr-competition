"""SimBackend: the digital twin (``chase.sim.core.VecTwin``) behind ``ChaseEnv``.

Two things live here:

* :class:`RecordingTwin` — a ``VecTwin`` subclass that records what the env needs for credit alignment but
  the twin does not keep: (a) one record **per scored UI tick** (env, active 'P' command seq, path_id, tick
  counters, flag, true per-axis centre differences) and (b) the global tick index at which every 'P' command
  was applied and the global tick index of the green snapshot carried by every packet.  ``chase/sim/*`` is
  untouched: everything is done by wrapping the twin's event handlers (``_ui_tick``, ``_rx_step``,
  ``_tx_step``, ``_pq_push``, ``next_packet``).
* :class:`SimBackend` — the batched backend interface the env is written against (``reset`` / ``next_packet``
  / ``send_position`` / ``send_config`` / ``client_delay_us`` / ``drain``) plus read-only ground truth.
  A real-wire adapter over ``TcpBackend`` would implement the same surface for B = 1 (without ``drain``).
"""
from __future__ import annotations

import numpy as np

from chase.sim.core import KIND_P, MS, Packet, VecTwin

__all__ = ["APPLY_DTYPE", "TICK_DTYPE", "RecordingTwin", "SimBackend"]

# one record per scored UI tick
TICK_DTYPE = np.dtype(
    [("env", np.int32), ("seq", np.int64), ("path_id", np.int64), ("tick", np.int64), ("tick_global", np.int64),
     ("t_us", np.int64), ("flag", np.bool_), ("dx", np.float32), ("dy", np.float32)]
)
# one record per applied 'P' command
APPLY_DTYPE = np.dtype(
    [("env", np.int32), ("seq", np.int64), ("tick_global", np.int64), ("t_apply_us", np.int64),
     ("path_id", np.int64), ("idx", np.int32)]
)


class RecordingTwin(VecTwin):
    """``VecTwin`` + per-tick / per-apply / per-packet bookkeeping (see the module docstring)."""

    def _alloc(self) -> None:
        super()._alloc()
        B = self.B
        self.active_seq = np.full(B, -1, np.int64)      # seq of the 'P' command currently shown as blue
        self.snap_tick_cur = np.zeros(B, np.int64)       # global tick index of snap_cur / snap_prev
        self.snap_tick_prev = np.zeros(B, np.int64)
        self.pq_snap = np.zeros((B, self.PQ), np.int64)  # snapshot tick of every in-flight packet
        self.last_pkt_snap_tick = np.zeros(B, np.int64)  # ... of the packet returned by next_packet()
        self.tick_log: list[np.ndarray] = []
        self.apply_log: list[np.ndarray] = []

    def reset(self, mask=None) -> None:
        super().reset(mask)
        e = self._ar if mask is None else np.flatnonzero(np.asarray(mask, bool))
        self.active_seq[e] = -1
        self.snap_tick_cur[e] = 0
        self.snap_tick_prev[e] = 0
        self.last_pkt_snap_tick[e] = 0
        if mask is None:
            self.tick_log.clear()
            self.apply_log.clear()

    # -- UI tick: record ground truth for every scored tick -------------------------------------------------
    def _ui_tick(self, e) -> None:
        t_tick = self.t_ui[e].copy()
        ticks_before = self.ticks[e].copy()
        super()._ui_tick(e)
        scored = self.ticks[e] > ticks_before  # end-of-path ticks reset the counter and draw nothing
        if not scored.any():
            return
        n = e[scored]
        rec = np.empty(n.size, TICK_DTYPE)
        rec["env"] = n
        rec["seq"] = self.active_seq[n]
        rec["path_id"] = self.path_id[n]
        rec["tick"] = self.ticks[n]
        rec["tick_global"] = self.n_ticks_total[n]
        rec["t_us"] = t_tick[scored]
        rec["flag"] = self.ex[n] | self.ey[n]
        # true per-axis centre difference (green centre - blue centre), SPEC section 3
        cg = (self.green_pos[n].astype(np.float64) + self.sg[n][:, None]) / 2.0
        cb = (self.blue_pos[n].astype(np.float64) + self.sb) / 2.0
        d = cg - cb
        rec["dx"] = d[:, 0]
        rec["dy"] = d[:, 1]
        self.tick_log.append(rec)

    # -- RX: track the active command and the global tick at which it took effect --------------------------
    def _rx_step(self, e, is_apply) -> None:
        n0 = len(self.applied_log)
        super()._rx_step(e, is_apply)
        for chunk in self.applied_log[n0:]:
            p = chunk[chunk["kind"] == KIND_P]
            if p.size == 0:
                continue
            env = p["env"]
            self.active_seq[env] = p["seq"]
            rec = np.empty(p.size, APPLY_DTYPE)
            rec["env"] = env
            rec["seq"] = p["seq"]
            rec["tick_global"] = self.n_ticks_total[env]
            rec["t_apply_us"] = p["t_apply_us"]
            rec["path_id"] = p["path_id"]
            rec["idx"] = p["idx"]
            self.apply_log.append(rec)

    # -- TX: remember which global tick each snapshot (and hence each packet) shows -------------------------
    def _tx_step(self, e) -> None:
        t = self.t_tx[e]
        refresh = (t - self.t_snap_last[e]) >= (self.tp["tx_snapshot_refresh"][e] * MS).astype(np.int64)
        r = e[refresh]
        if r.size:
            self.snap_tick_prev[r] = self.snap_tick_cur[r]
            self.snap_tick_cur[r] = self.n_ticks_total[r]
        super()._tx_step(e)

    def _pq_push(self, e, t_arr, fields, flags) -> None:
        if e.size == 0:
            return
        ok = self.pq_count[e] < self.PQ
        super()._pq_push(e, t_arr, fields, flags)
        eo = e[ok]
        if eo.size:
            slot = (self.pq_head[eo] + self.pq_count[eo] - 1) % self.PQ
            self.pq_snap[eo, slot] = self.snap_tick_prev[eo]

    def next_packet(self) -> Packet:
        self._advance(until_packet=True)
        self.last_pkt_snap_tick = self.pq_snap[self._ar, self.pq_head].copy()
        return super().next_packet()  # its own _advance is then a no-op

    def packets_until(self, t_us) -> list[tuple[np.ndarray, Packet]]:
        """Command-clock driver: advance every env to ``t_us`` (all UI/RX/TX events with time <= t_us, via
        ``VecTwin.advance_to``) and pop every packet that arrived at or before it, in arrival order.

        Returns a list of ``(mask, packet)`` batches: batch r holds the r-th packet of every env that received at
        least r + 1 packets (``mask`` bool[B]; packet arrays are full length, values outside ``mask`` are 0).
        ``last_pkt_snap_tick`` is updated for the masked envs at each batch.  Packets arriving later stay queued.
        """
        t = np.broadcast_to(np.asarray(t_us, np.int64), (self.B,))
        self.advance_to(t)
        ar = self._ar
        out: list[tuple[np.ndarray, Packet]] = []
        while True:
            slot = self.pq_head
            has = (self.pq_count > 0) & (self.pq_t[ar, slot] <= t)
            if not has.any():
                break
            e = np.flatnonzero(has)
            s = slot[e]
            self.last_pkt_snap_tick[e] = self.pq_snap[e, s]
            tt = np.zeros(self.B, np.int64)
            f = np.zeros((self.B, 4), np.int32)
            fl = np.zeros((self.B, 2), bool)
            tt[e] = self.pq_t[e, s]
            f[e] = self.pq_f[e, s]
            fl[e] = self.pq_e[e, s]
            self.pq_head[e] = (s + 1) % self.PQ
            self.pq_count[e] -= 1
            out.append((has, Packet(tt, f[:, 0], f[:, 1], f[:, 2], f[:, 3], fl[:, 0], fl[:, 1])))
        return out

    def drain_tick_log(self) -> list[np.ndarray]:
        out, self.tick_log = self.tick_log, []
        return out

    def drain_apply_log(self) -> list[np.ndarray]:
        out, self.apply_log = self.apply_log, []
        return out


class SimBackend:
    """Batched backend over :class:`RecordingTwin`.  ``reset`` builds a fresh twin from ``(seed, speed, size)``."""

    def __init__(self, B: int, spec: dict, profile: dict, mode: str = "testing", seeds_file=None) -> None:
        self.B = int(B)
        self.spec = spec
        self.profile = profile
        self.mode = mode
        self.seeds_file = seeds_file
        self.twin: RecordingTwin | None = None

    # -- lifecycle ------------------------------------------------------------------------------------------
    def reset(self, seed: int, speed, size) -> RecordingTwin:
        self.twin = RecordingTwin(self.B, self.spec, self.profile, int(seed), speed=speed, size=size,
                                  mode=self.mode, seeds_file=self.seeds_file)
        return self.twin

    def _tw(self) -> RecordingTwin:
        if self.twin is None:
            raise RuntimeError("SimBackend.reset() must be called first")
        return self.twin

    # -- the wire -------------------------------------------------------------------------------------------
    def next_packet(self) -> Packet:
        return self._tw().next_packet()

    def packets_until(self, t_us) -> list[tuple[np.ndarray, Packet]]:
        """Advance to ``t_us`` and pop the packets that arrived at or before it (see ``RecordingTwin``)."""
        return self._tw().packets_until(t_us)

    def client_delay_us(self) -> np.ndarray:
        return self._tw().client_delay_us()

    def send_position(self, x, y, t_send_us, mask=None) -> np.ndarray:
        """'P' per env (``mask`` bool[B]: only those envs send; seq -1 elsewhere)."""
        return self._tw().send_command(x, y, t_send_us, mask=mask)

    def send_config(self, speed, size, t_send_us) -> np.ndarray:
        return self._tw().send_config(speed, size, t_send_us)

    def drain(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """(tick records, apply records) since the last drain; the twin's own applied_log is discarded."""
        tw = self._tw()
        tw.drain_applied_log()
        return tw.drain_tick_log(), tw.drain_apply_log()

    @property
    def obs_abs_diff(self) -> np.ndarray:
        """Ground-truth semantics of packet bytes 8-15 per env (the env does NOT use it: it auto-detects)."""
        return self._tw().tp["obs_abs_diff"]

    # -- ground truth (read-only) ---------------------------------------------------------------------------
    @property
    def last_pkt_snap_tick(self) -> np.ndarray:
        return self._tw().last_pkt_snap_tick

    def error_pct(self) -> np.ndarray:
        return self._tw().error_pct()

    def pkt_queue(self) -> np.ndarray:
        """Packets the app has sent that the client has not ingested yet, per env (ground truth)."""
        return self._tw().pq_count.copy()

    def pending_cmds(self) -> np.ndarray:
        """Commands sent but not yet applied by the app's RX loop, per env (queue backlog; ground truth)."""
        return self._tw().cq_count.copy()

    def ui_period_us(self) -> np.ndarray:
        return (self._tw().tp["ui_tick"] * MS).astype(np.int64)

    def net_median_us(self) -> np.ndarray:
        return (self._tw().tp["net_one_way_median"] * MS).astype(np.int64)
