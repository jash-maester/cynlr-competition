"""Config, atomic file IO and small OS helpers shared by the online supervisor / actor / learner.

Windows rules: files are replaced atomically with a temp file + os.replace (retried: on Windows the replace fails
while another process has the destination open), every text write names encoding="utf-8", paths are pathlib.
"""
from __future__ import annotations

import copy
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "online_sac.yaml"
STOP_FILE = "STOP"


# ---------------------------------------------------------------------------------------------- config
def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_overrides(items: list[str] | None) -> dict:
    """['a.b=1', 'c=[1, 2]'] -> {'a': {'b': 1}, 'c': [1, 2]} (values parsed as YAML)."""
    out: dict = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"override {it!r} is not key=value")
        key, val = it.split("=", 1)
        node = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """The defaults file (configs/online_sac.yaml), then `path` (if another file), then `overrides`."""
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if path is not None and Path(path).resolve() != DEFAULT_CONFIG.resolve():
        cfg = deep_merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    return deep_merge(cfg, overrides or {})


def mask(v: Any) -> int | None:
    if v is None:
        return None
    return int(v, 0) if isinstance(v, str) else int(v)


# ---------------------------------------------------------------------------------------------- atomic IO
def _replace(tmp: Path, path: Path, retries: int = 50, wait_s: float = 0.02) -> None:
    for i in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: destination open in another process; retry briefly
            if i == retries - 1:
                raise
            time.sleep(wait_s)


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    _replace(tmp, path)


def atomic_write_text(path: str | Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=1, default=_json_default))


def atomic_write_with(path: str | Path, writer) -> None:
    """`writer(fileobj)` writes the content (np.savez, torch.save, ...); the file is then atomically moved."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    _replace(tmp, path)


def read_json(path: str | Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _json_default(o: Any) -> Any:
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    return str(o)


class CsvAppender:
    """Appends dict rows to a CSV (header written once; columns fixed by the first row). Survives restarts: if the
    file exists its header is reused."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.fields: list[str] | None = None
        if self.path.exists():
            try:
                with open(self.path, encoding="utf-8", newline="") as f:
                    self.fields = next(csv.reader(f), None)
            except OSError:
                self.fields = None

    def append(self, row: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = self.fields is None
        if new:
            self.fields = list(row)
        with open(self.path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: _fmt(row.get(k, "")) for k in self.fields})


def _fmt(v: Any) -> Any:
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


class EventLog:
    """JSON-lines event log (mode changes, trust-region changes, reconnects, exceptions)."""

    def __init__(self, path: str | Path, echo: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo
        self.n = 0

    def __call__(self, kind: str, **kw: Any) -> None:
        rec = {"wall": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, **kw}
        line = json.dumps(rec, default=_json_default)
        self.n += 1
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass
        if self.echo:
            print(line, file=sys.stderr, flush=True)


def stop_requested(run_dir: str | Path) -> bool:
    return (Path(run_dir) / STOP_FILE).exists()


# ---------------------------------------------------------------------------------------------- Windows
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002


def keep_awake() -> bool:
    """Windows: keep the system and display awake while this thread lives (no-op elsewhere)."""
    if sys.platform != "win32":
        return False
    import ctypes

    flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
    return bool(ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags)))
