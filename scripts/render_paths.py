"""Render the app's path pipeline (seeds -> ramp -> B-spline fit) for the saved seed files aaa/bbb at
n ∈ {100, 500}, a chain of random paths, and a uniform-vs-average knot comparison, to reports/figures/paths_*.png.

    uv run python scripts/render_paths.py [--out reports/figures]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chase.sim import path as sp

# categorical slots 1-4 of the reference palette, text/surface tokens
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "ink": "#0b0b0b",
     "muted": "#52514e", "grid": "#e4e3df", "surface": "#fcfcfb"}  # fmt: skip


def style(ax, p: sp.PathParams, title: str):
    ax.set_facecolor(C["surface"])
    ax.set_xlim(0, p.pane_w)
    ax.set_ylim(p.pane_h, 0)  # screen coordinates: y down
    ax.set_aspect("equal")
    ax.set_title(title, color=C["ink"], fontsize=10, loc="left")
    ax.tick_params(colors=C["muted"], labelsize=8)
    for s in ax.spines.values():
        s.set_color(C["grid"])
    ax.grid(True, color=C["grid"], linewidth=0.6)
    # seed rectangle (inset)
    ax.add_patch(plt.Rectangle((p.inset, p.inset), *p.seed_range, fill=False, ls=":", lw=0.8, ec=C["muted"]))


def draw_path(ax, g: sp.GeneratedPath, color: str, label: str, show_ramp: bool = True):
    if show_ramp:
        ax.plot(g.ramp[:, 0], g.ramp[:, 1], color=C["muted"], lw=0.8, ls="--", label="ramp polyline")
    ax.plot(g.path[:, 0], g.path[:, 1], color=color, lw=2, label=label)
    ax.plot(g.seeds[:, 0], g.seeds[:, 1], "o", ms=6, mfc="white", mec=C["ink"], mew=1.2, label="seeds")
    ax.plot(g.fit[0, 0], g.fit[0, 1], "s", ms=5, color=C["orange"], label="fit start (dropped)")
    for i, s in enumerate(g.seeds):
        ax.annotate(f"s{i}", s, textcoords="offset points", xytext=(6, -6), fontsize=8, color=C["muted"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "figures"))
    ap.add_argument("--data", default=str(ROOT / "re" / "extracted" / "app" / "data"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = yaml.safe_load((ROOT / "configs" / "spec.yaml").read_text())
    p = sp.PathParams.from_spec(spec)

    # 1. saved seed files at n = 100 and 500
    for name in ("aaa", "bbb"):
        f = Path(a.data) / name
        if not f.exists():
            print("missing", f)
            continue
        seeds = sp.load_seed_file(f)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=110)
        for ax, n in zip(axes, (100, 500)):
            g = sp.path_from_seeds(seeds, n, p)
            _, d = sp.bspline_fit(g.ramp, p.degree, p.n_ctrl, p.param, p.knots, return_details=True)
            dev = max(np.linalg.norm(g.fit[0] - seeds[0]), np.linalg.norm(g.fit[-1] - seeds[-1]))
            style(ax, p, f"{name}  n={n}  ({len(g.path)} pts, endpoint dev {dev:.2f} px, rms {np.sqrt(d['residue']):.1f} px)")
            draw_path(ax, g, C["blue"], "B-spline fit (path)")
            ax.plot(d["c"][:, 0], d["c"][:, 1], "x", ms=5, color=C["aqua"], label="control points")
        axes[0].legend(fontsize=8, loc="lower right", framealpha=0.9)
        fig.suptitle(f"Seed file {name}: ramp polyline -> cubic B-spline (10 ctrl pts, centripetal)", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / f"paths_{name}.png")
        plt.close(fig)
        print("wrote", out / f"paths_{name}.png")

    # 2. a chain of random paths (Testing mode): each starts where the previous ended, like "All Paths Traced"
    rng = np.random.default_rng(2026)
    fig, ax = plt.subplots(figsize=(8, 6.2), dpi=110)
    style(ax, p, "Testing mode: 4 consecutive random paths from (0,0), n=200")
    last = (0, 0)
    for i, col in enumerate((C["blue"], C["orange"], C["aqua"], C["yellow"])):
        g = sp.generate_path_full(rng, last, 200, p)
        ax.plot(g.ramp[:, 0], g.ramp[:, 1], color=C["muted"], lw=0.6, ls="--")
        ax.plot(g.path[:, 0], g.path[:, 1], color=col, lw=2, label=f"path {i + 1}")
        ax.plot(g.seeds[:, 0], g.seeds[:, 1], "o", ms=5, mfc="white", mec=C["ink"], mew=1.1)
        last = tuple(sp.clip_to_box(sp.round_half_even(g.path[-1]), (p.inset, p.inset, p.pane_w - p.inset, p.pane_h - p.inset)))
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out / "paths_random.png")
    plt.close(fig)
    print("wrote", out / "paths_random.png")

    # 3. knot placement comparison on aaa (uniform vs Piegl–Tiller averaging)
    f = Path(a.data) / "aaa"
    if f.exists():
        seeds = sp.load_seed_file(f)
        fig, ax = plt.subplots(figsize=(8, 6.2), dpi=110)
        g_u = sp.path_from_seeds(seeds, 300, p)
        g_a = sp.path_from_seeds(seeds, 300, sp.PathParams.from_spec(spec, knots="average"))
        diff = np.linalg.norm(g_u.fit - g_a.fit, axis=1)
        style(ax, p, f"aaa n=300: uniform vs averaged knots (max |Δ| {diff.max():.1f} px, mean {diff.mean():.1f} px)")
        ax.plot(g_u.ramp[:, 0], g_u.ramp[:, 1], color=C["muted"], lw=0.6, ls="--", label="ramp polyline")
        ax.plot(g_u.path[:, 0], g_u.path[:, 1], color=C["blue"], lw=2, label="uniform knots (default)")
        ax.plot(g_a.path[:, 0], g_a.path[:, 1], color=C["orange"], lw=1.6, ls="-.", label="averaged knots (P&T 9.69)")
        ax.plot(seeds[:, 0], seeds[:, 1], "o", ms=5, mfc="white", mec=C["ink"], mew=1.1, label="seeds")
        ax.legend(fontsize=8, loc="lower right", framealpha=0.9)
        fig.tight_layout()
        fig.savefig(out / "paths_knots_compare.png")
        plt.close(fig)
        print("wrote", out / "paths_knots_compare.png")


if __name__ == "__main__":
    main()
