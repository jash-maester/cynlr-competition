# chase.sim interface contract (WF-2)

All numbers come from `configs/spec.yaml` (behaviour) and `configs/sim_profiles.yaml` (timing/noise); modules take them as
plain dicts/dataclasses, never hard-code SPEC values. Positions are pane pixels, top-left corners, int32 (x, y). Time is µs int64.

## path.py  (SIM-2)
```python
@dataclass(frozen=True) PathParams: pane_w:int; pane_h:int; inset:int=28; degree:int=3; n_ctrl:int=10; param:str="centripetal"
sample_seeds(rng, last_pos:(int,int), p:PathParams) -> np.ndarray[int32,(4,2)]     # [last] + 3 × U[inset, W-inset) × U[inset, H-inset)
ramp_polyline(seeds:(4,2), n:int) -> np.ndarray[float64,(3n,2)]                    # NI Ramp Pattern by Samples per segment, endpoints included
bspline_fit(poly:(M,2), degree=3, n_ctrl=10, param="centripetal") -> (M,2) float64  # least-squares B-spline, evaluated at the same params
generate_path(rng, last_pos, n:int, p:PathParams) -> np.ndarray[float64,(3n-1,2)]   # bspline_fit(ramp)[1:]
load_seed_file(path) -> np.ndarray[int32,(k,2)]                                     # big-endian: i32 count, then (x,y) pairs
round_half_even(a: np.ndarray) -> np.ndarray[int32]
clip_to_box(pos:(...,2) int32, box:(L,T,R,B)) -> int32                              # In Range and Coerce (lower incl., upper excl.)
```

## bounds.py  (SIM-3)
```python
tolerance(speed:float, size_pct:float, c:dict) -> float           # T = (c.size_coeff*size + c.speed_coeff*(1-(speed-c.speed_offset)/c.speed_span))/c.divisor
green_size(size_pct:float) -> int                                  # round_half_even(0.56*size_pct)
target_blue(pg:(...,2), sg:int, sb:int=20) -> (...,2)              # pg + sg - sb
flags(pg, pb, sg, sb, T, strict:bool) -> (ex, ey) bool arrays      # |(pg+sg)/2 - (pb+sb)/2| > T  (or >=)
class PathScore(B): err_cnt[B], ticks[B]; tick(err_mask); reset(mask); error_pct() -> float[B]
```

## timing.py  (SIM-4)
```python
@dataclass TimingParams   # all times ms unless noted
  ui_tick, ui_jitter_sigma, stall_prob, stall_min, stall_max, junction_extra_ticks(int),
  tx_period, tx_jitter_sigma, tx_snapshot_refresh, rx_apply_floor, rx_idle_timeout, rx_idle_jump(bool),
  net_one_way_median, net_one_way_log_sigma, client_compute, client_spike_prob, client_spike_ms,
  obs_drop_p, obs_dup_p, cmd_drop_p, obs_noise_sigma(px),
  strict_cmp(bool), end_test_strict(bool), obs_abs_diff(bool), tcp_speed_regenerates(bool)
sample_timing(rng, profile:dict) -> TimingParams      # profile values are scalars or [lo, hi] ranges (uniform), bools or [true,false]
load_profiles(path="configs/sim_profiles.yaml") -> dict[name -> profile dict]   # ideal, nominal, vm, harsh, ood
```

## core.py  (SIM-5) — VecTwin, B independent app instances, vectorised
```python
class VecTwin:
    def __init__(self, B:int, spec:dict, profile:dict, seed:int, speed=None, size=None, mode="testing"|"learning", seeds_file=None)
    def reset(self, mask=None) -> None                      # new episode(s): resample timing params, geometry, path; t=0
    def next_packet(self) -> Packet                        # advance every env to its NEXT packet arrival at the client; returns
        # Packet: t_us[B] int64 (client arrival time), gx, gy, f8, f9 int32[B], ex, ey bool[B]   (f8/f9 = |diff| or blue pos per obs_abs_diff)
    def send_command(self, x:int32[B], y:int32[B], t_send_us:int64[B], mask=None) -> None   # 'P'; arrives after net delay; applied at the RX loop
    def send_config(self, speed, size, t_send_us, mask=None) -> None                          # 'C'
    # ground truth (read-only arrays, length B): t_now_us, idx, green_pos(B,2), blue_pos(B,2), sg, sb, T, err_cnt, ticks, path_id,
    #   n (samples/segment), size_pct, speed, pane_w, pane_h, timing (list[TimingParams]), junction (bool: first tick of a new path)
    # bookkeeping for credit alignment: for each applied command, the (path_id, idx) at which it took effect → applied_log
    def error_pct(self) -> float[B]                        # current path's Error % as the app would display it
    def oracle_target(self, t_us) -> (B,2) int32           # blue position that would be inside at time t_us (for the oracle policy)
class SingleTwin(TwinLike): wraps VecTwin(B=1) for the real-time stub server:
    advance_to(t_us) ; apply_command(x,y) ; apply_config(speed,size) ; packet_fields() -> (gx,gy,f8,f9,ex,ey) ; next_tx_time_us
```

## server.py / backends (SIM-6, SIM-7)
```python
class TwinLike(Protocol): advance_to(t_us); apply_command(x,y); apply_config(speed,size); packet_fields(); next_tx_time_us -> int
run_stub_server(twin:TwinLike, host="127.0.0.1", port=6102, tx_period_ms=6.5)   # asyncio; single client; app RX semantics (3+10/14 CRLF reads,
    # 30 ms idle → optional jump, clamp, 2000 B flush on bad header); sends 20 B packets on the TX schedule
class TcpBackend: connect(host, port); recv_latest() -> (t_arrival_us, Observation)|None (non-blocking, drains); send_position(x,y);
    send_config(speed,size); close(); auto-detects bytes 8–15 semantics; reconnect on desync
Log schema (parquet, chase/logging.py): packets(t_arrival_us, gx, gy, f8, f9, ex, ey), commands(t_send_us, kind, a, b); session meta json
class ReplayBackend: same interface as TcpBackend, replays a log deterministically
```
