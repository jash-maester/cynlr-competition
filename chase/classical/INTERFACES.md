# Controller interface (WF-3a)

A controller is a pure client-side object: it sees only what the real app sends (packets) and decides the blue command.
It is driven either per packet or on a command clock, so it must work when `command()` is called between packets.

```python
@dataclass
class ControllerConfig:
    speed: int                 # the Speed setting we believe the app has (may not equal the true N!)
    size: float                # Size % we set via 'C' (trusted: Sg = round_half_even(0.56*size))
    pane_w_guess: int = 1520
    pane_h_guess: int = 1170
    tick_ms_guess: float = 5.5
    snapshot_ms_guess: float = 36.0
    obs_mode: str = "abs_diff"  # or "blue_pos"; the TcpBackend auto-detects and passes it

class Controller(Protocol):
    name: str
    def reset(self, cfg: ControllerConfig) -> None: ...
    def observe(self, t_us: int, gx: int, gy: int, f8: int, f9: int, ex: bool, ey: bool) -> None: ...   # every packet
    def command(self, t_us: int) -> tuple[int, int]: ...      # blue TOP-LEFT to send now; may be called between packets
    def diagnostics(self) -> dict: ...                          # estimates for logging / obs features (n_hat, tick_ms_hat, phase_hat,
                                                                # d_hat_ms, junction_age_ticks, base_xy, sigma_xy ...)
```
Env integration (`ChaseEnv(action_mode="controller", controllers=[...])`): the env calls `observe` on every packet and `command`
at each send instant (packet-driven or `command_clock_ms`). Residual SAC later uses `command()` as its base.
Registry: `chase.classical.registry.make(name, **kw)`; names: echo, lead, poly, abg, kalman_ca, kalman_cj, imm, spline, hedge…
