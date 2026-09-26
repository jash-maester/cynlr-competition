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


_PRIORITY = {"normal": 0x00000020, "above_normal": 0x00008000, "high": 0x00000080}


def tune_process(priority: str | None = None, affinity_mask: int | None = None) -> dict:
    """Windows only, this process only (undone when it exits): set the priority class and/or CPU affinity.

    Defaults come from the environment: ``CHASE_PRIORITY`` (normal | above_normal | high) and ``CHASE_AFFINITY``
    (hex or decimal logical-CPU mask, e.g. ``0x30`` = CPUs 4-5). Realtime is deliberately not offered.
    """
    import os

    priority = priority or os.environ.get("CHASE_PRIORITY")
    if affinity_mask is None and os.environ.get("CHASE_AFFINITY"):
        affinity_mask = int(os.environ["CHASE_AFFINITY"], 0)
    out: dict = {}
    if sys.platform != "win32" or (priority is None and affinity_mask is None):
        return out
    import ctypes

    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    h = ctypes.c_void_p(k32.GetCurrentProcess())
    if priority is not None:
        if priority not in _PRIORITY:
            raise ValueError(f"priority must be one of {sorted(_PRIORITY)}, got {priority!r}")
        out["priority"] = (priority, bool(k32.SetPriorityClass(h, _PRIORITY[priority])))
    if affinity_mask is not None:
        out["affinity"] = (hex(affinity_mask), bool(k32.SetProcessAffinityMask(h, ctypes.c_size_t(affinity_mask))))
    return out


def _release() -> None:
    global _ACTIVE_MS
    if _ACTIVE_MS is None:
        return
    import ctypes

    ctypes.WinDLL("winmm").timeEndPeriod(_ACTIVE_MS)
    _ACTIVE_MS = None
