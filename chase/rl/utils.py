"""Config loading (default + override YAML) and a CPU inference-latency benchmark for exported actors."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "sac_default.yaml"


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None, default: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load ``default`` YAML and deep-merge ``path`` (if given) on top of it."""
    with open(default) as f:
        cfg = yaml.safe_load(f) or {}
    if path is not None:
        with open(path) as f:
            cfg = _deep_update(cfg, yaml.safe_load(f) or {})
    return cfg


def benchmark_actor_latency(
    module: torch.nn.Module, obs_dim: int, n_iter: int = 2000, n_warmup: int = 200, threads: int = 1
) -> dict[str, float]:
    """Single-observation forward latency (ms) under ``inference_mode`` on CPU. Returns mean/p50/p95."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    obs = torch.zeros(1, obs_dim)
    times = np.empty(n_iter)
    try:
        with torch.inference_mode():
            for _ in range(n_warmup):
                module(obs)
            for i in range(n_iter):
                t0 = time.perf_counter()
                module(obs)
                times[i] = time.perf_counter() - t0
    finally:
        torch.set_num_threads(prev_threads)
    ms = times * 1e3
    return {"mean_ms": float(ms.mean()), "p50_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95))}
