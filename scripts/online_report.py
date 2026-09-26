"""Morning summary of an online SAC run: hourly table + every EVAL / ECHO window.

    uv run python scripts/online_report.py runs/online/<run>
    uv run python scripts/online_report.py --latest

Hit % = packets with both live flags False. "reach" = packets whose ideal blue (green + Sg - 20) lies inside the
command box (probed reach): the honest number, since outside it the best possible command sits at the edge.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _f(v: str | None) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _t(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S")  # noqa: DTZ007 - local wall time written by the actor


def read_csv(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Agg:
    """Packet-weighted hit rates of a set of metrics rows."""

    def __init__(self) -> None:
        self.pk = self.hit = self.pk_r = self.hit_r = self.pk_u = self.hit_u = 0.0
        self.dec_w = self.app = 0.0
        self.secs = 0.0

    def add(self, r: dict) -> None:
        pk, pkr = _f(r.get("packets")), _f(r.get("packets_reach"))
        if not math.isfinite(pk) or pk <= 0:
            self.secs += _f(r.get("interval_s")) if math.isfinite(_f(r.get("interval_s"))) else 0.0
            return
        pkr = pkr if math.isfinite(pkr) else 0.0
        pku = pk - pkr
        self.pk += pk
        self.hit += pk * _nz(_f(r.get("hit_pct"))) / 100.0
        self.pk_r += pkr
        self.hit_r += pkr * _nz(_f(r.get("hit_pct_reach"))) / 100.0
        self.pk_u += pku
        self.hit_u += pku * _nz(_f(r.get("hit_pct_unreach"))) / 100.0
        iv = _f(r.get("interval_s"))
        iv = iv if math.isfinite(iv) else 0.0
        self.secs += iv
        a = _f(r.get("applied_pct"))
        if math.isfinite(a):
            self.dec_w += iv
            self.app += iv * a

    @staticmethod
    def _p(a: float, b: float) -> str:
        return f"{100.0 * a / b:5.1f}" if b > 0 else "    -"

    def hit_s(self) -> str:
        return self._p(self.hit, self.pk)

    def reach_s(self) -> str:
        return self._p(self.hit_r, self.pk_r)

    def unreach_s(self) -> str:
        return self._p(self.hit_u, self.pk_u)

    def unreach_share_s(self) -> str:
        return self._p(self.pk_u, self.pk)

    def applied_s(self) -> str:
        return f"{self.app / self.dec_w:5.1f}" if self.dec_w > 0 else "    -"

    def reach_pct(self) -> float:
        return 100.0 * self.hit_r / self.pk_r if self.pk_r > 0 else float("nan")


def _nz(x: float) -> float:
    return x if math.isfinite(x) else 0.0


def windows(rows: list[dict], mode: str) -> list[tuple[str, Agg]]:
    out: list[tuple[str, Agg]] = []
    cur: Agg | None = None
    start = ""
    for r in rows:
        if r.get("mode") == mode:
            if cur is None:
                cur, start = Agg(), r["wall"]
            cur.add(r)
        elif cur is not None:
            out.append((start, cur))
            cur = None
    if cur is not None:
        out.append((start, cur))
    return out


def report(run_dir: Path, out=print) -> dict:
    rows = read_csv(run_dir / "metrics.csv")
    lrows = read_csv(run_dir / "learner_metrics.csv")
    if not rows:
        out(f"no metrics.csv rows in {run_dir}")
        return {}
    t0 = _t(rows[0]["wall"])
    hours: dict[int, list[dict]] = {}
    for r in rows:
        h = int((_t(r["wall"]) - t0).total_seconds() // 3600)
        hours.setdefault(h, []).append(r)
    out(f"online SAC run {run_dir.name}: {rows[0]['wall']} .. {rows[-1]['wall']}  ({len(rows)} metrics rows)")
    out("hit % = both flags False; reach = packets whose ideal blue is inside the command box (honest number)")
    hdr = (f"{'hour':>4} | {'train':>5} {'reach':>5} | {'eval':>5} {'reach':>5} | {'echo':>5} {'reach':>5} | "
           f"{'unrch%':>6} {'appl%':>5} {'hold_s':>6} {'probes':>6} | {'box x_hi,y_hi':>13} {'wver':>5} | "
           f"{'updates':>8} {'alpha':>7} {'q_loss':>8}")
    out(hdr)
    out("-" * len(hdr))
    summary = {}
    for h in sorted(hours):
        rs = hours[h]
        per = {m: Agg() for m in ("train", "eval", "echo")}
        alla = Agg()
        hold_s = 0.0
        for r in rs:
            if r["mode"] in per:
                per[r["mode"]].add(r)
                alla.add(r)
            if r["mode"] == "hold":
                hold_s += _nz(_f(r.get("interval_s")))
        last = rs[-1]
        t_end = _t(last["wall"])
        lr = [x for x in lrows if _t(x["wall"]) <= t_end]
        lm = lr[-1] if lr else {}
        out(f"{h:>4} | {per['train'].hit_s()} {per['train'].reach_s()} | {per['eval'].hit_s()} {per['eval'].reach_s()}"
            f" | {per['echo'].hit_s()} {per['echo'].reach_s()} | {alla.unreach_share_s():>6} {alla.applied_s()}"
            f" {hold_s:6.0f} {last.get('probes', '-'):>6} | {last.get('x_hi', '?'):>6},{last.get('y_hi', '?'):<6}"
            f" {last.get('weights_version', '-'):>5} | {lm.get('updates', '-'):>8} {_f(lm.get('alpha')):7.4f}"
            f" {_f(lm.get('critic_loss')):8.4f}")
        summary[h] = {m: per[m].reach_pct() for m in per}
    for mode in ("eval", "echo"):
        ws = windows(rows, mode)
        out(f"\n{mode.upper()} windows ({len(ws)}): start | min | hit % | hit % reach | hit % unreach | unreach %")
        for start, a in ws:
            out(f"  {start} | {a.secs / 60:4.1f} | {a.hit_s()} | {a.reach_s()} | {a.unreach_s()} | "
                f"{a.unreach_share_s()}")
    ev = [a.reach_pct() for _, a in windows(rows, "eval") if a.pk_r > 0]
    ec = [a.reach_pct() for _, a in windows(rows, "echo") if a.pk_r > 0]
    if ev and ec:
        out(f"\nreach hit %: echo mean {sum(ec) / len(ec):.1f} (n={len(ec)}); eval first {ev[0]:.1f}, "
            f"last {ev[-1]:.1f}, best {max(ev):.1f} (n={len(ev)})")
    return {"hours": summary, "eval_reach": ev, "echo_reach": ec}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="hourly summary of an online SAC run")
    ap.add_argument("run_dir", nargs="?", default=None)
    ap.add_argument("--latest", action="store_true", help="the newest run under runs/online/")
    a = ap.parse_args(argv)
    if a.run_dir:
        run_dir = Path(a.run_dir)
    else:
        runs = sorted((p for p in (ROOT / "runs" / "online").glob("*") if (p / "metrics.csv").exists()),
                      key=lambda p: (p / "metrics.csv").stat().st_mtime)
        if not runs:
            print("no runs under runs/online/")
            return 1
        run_dir = runs[-1]
    report(run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
