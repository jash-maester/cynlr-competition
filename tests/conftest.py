"""Session-wide test setup."""
from chase.platform_timing import enable_high_res_timer

# Windows: real-time tests (stub server, live client) need 1 ms timer resolution, as the live tools request it.
enable_high_res_timer()
