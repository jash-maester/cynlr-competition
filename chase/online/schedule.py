"""Actor mode schedule: EVAL (deterministic) and ECHO (a = 0) windows inside the training stream.

Minutes since the actor started, m:
  echo  m in [k * echo_every, k * echo_every + echo_len)  for k >= 1 (and k = 0 if echo_at_start)
  eval  m in [s, s + eval_len), s = k * eval_every (k >= 1), moved to the end of an echo window it would start in
  train otherwise
"""
from __future__ import annotations

import math


def scheduled_mode(elapsed_s: float, eval_every_min: float = 20.0, eval_len_min: float = 2.0,
                   echo_every_min: float = 60.0, echo_len_min: float = 1.0, echo_at_start: bool = True) -> str:
    m = max(0.0, float(elapsed_s)) / 60.0
    E, Le = float(echo_every_min), float(echo_len_min)

    def echo_window_at(t: float) -> float | None:
        """End of the echo window containing minute t, or None."""
        if E <= 0 or Le <= 0:
            return None
        k = math.floor(t / E)
        if (k >= 1 or echo_at_start) and t - k * E < Le:
            return k * E + Le
        return None

    if echo_window_at(m) is not None:
        return "echo"
    V, Lv = float(eval_every_min), float(eval_len_min)
    if V > 0 and Lv > 0:
        k = math.floor(m / V)
        for kk in (k, k - 1):  # a shifted window may still cover m
            if kk < 1:
                continue
            s = kk * V
            end_echo = echo_window_at(s)
            if end_echo is not None:
                s = end_echo
            if s <= m < s + Lv:
                return "eval"
    return "train"


def mode_from_config(elapsed_s: float, c: dict) -> str:
    return scheduled_mode(elapsed_s, c.get("eval_every_min", 20.0), c.get("eval_len_min", 2.0),
                          c.get("echo_every_min", 60.0), c.get("echo_len_min", 1.0), c.get("echo_at_start", True))
