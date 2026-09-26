"""Platform timing helpers.

Windows' default system timer ticks every ~15.6 ms, and since Windows 10 2004 the resolution a program gets is
per-process: every `select()` / socket / asyncio wait in *this* process is rounded up to that tick unless the
process asks for more with `timeBeginPeriod`. The app (LabVIEW) requests 1 ms for itself; our client has to do the
same, otherwise its 5.5 ms command clock and packet reads run at ~16 ms (measured on the test laptop: packets
every 14 ms instead of 6.5, commands every 16 ms instead of 5.5). No-op on macOS / Linux.
"""
from __future__ import annotations

import atexit
import sys

_ACTIVE_MS: int | None = None


def enable_high_res_timer(ms: int = 1) -> bool:
    """Request `ms` timer resolution for this process (Windows only). Idempotent; released at exit.

    Returns True if a request was made (Windows), False elsewhere.
    """
    global _ACTIVE_MS
    if sys.platform != "win32":
        return False
    if _ACTIVE_MS is not None:
        return True
    import ctypes

    winmm = ctypes.WinDLL("winmm")
    if winmm.timeBeginPeriod(int(ms)) != 0:  # TIMERR_NOERROR == 0
        return False
    _ACTIVE_MS = int(ms)
    atexit.register(_release)
    return True


def _release() -> None:
    global _ACTIVE_MS
    if _ACTIVE_MS is None:
        return
    import ctypes

    ctypes.WinDLL("winmm").timeEndPeriod(_ACTIVE_MS)
    _ACTIVE_MS = None
