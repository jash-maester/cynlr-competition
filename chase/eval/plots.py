"""Figures for the evaluation report (EV-2).  Every function takes plain arrays and returns a matplotlib
``Figure`` (Agg backend; ``fig.savefig(...)`` is the caller's job), so each one is testable without the twin.

* :func:`heatmap_grid`        N x size heatmaps of mean Error % (rows = profiles, columns = methods);
* :func:`trajectory_overlay`  one path: true green (green), the stale packet green the client saw (light
                              aqua), the blue commands (blue), flagged ticks marked (red);
* :func:`error_vs_time`       |error| / tolerance over time with the flags, several methods (base vs residual)
                              around a junction;
* :func:`delay_trace`         the delay estimate d-hat against the true send -> apply delay of every command;
* :func:`training_curves`     eval mean Error % vs steps for one or more runs with the base as a reference line.

Colours follow one fixed categorical order (blue = commands / residual, orange = base, green = true green,
aqua = stale green, red = flagged) and a single-hue sequential ramp for magnitudes.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.figure import Figure

__all__ = [
    "COLORS",
    "delay_trace",
    "error_vs_time",
    "heatmap",
    "heatmap_grid",
    "training_curves",
    "trajectory_overlay",
]

COLORS = {
    "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "magenta": "#e87ba4",
    "green": "#008300", "violet": "#4a3aa7", "red": "#e34948",
    "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7",
    "surface": "#fcfcfb",
}
SERIES = [COLORS[k] for k in ("blue", "orange", "aqua", "yellow", "magenta", "violet", "green", "red")]
BLUES = LinearSegmentedColormap.from_list(
    "chase_blues", ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def _style(ax) -> None:
    ax.set_facecolor(COLORS["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLORS["axis"])
    ax.tick_params(colors=COLORS["muted"], labelsize=8, length=3)
    ax.xaxis.label.set_color(COLORS["ink2"])
    ax.yaxis.label.set_color(COLORS["ink2"])
    ax.title.set_color(COLORS["ink"])
    ax.grid(True, color=COLORS["grid"], linewidth=0.6)
    ax.set_axisbelow(True)


def _legend(ax, **kw) -> None:
    handles, _labels = ax.get_legend_handles_labels()
    if not handles:
        return
    leg = ax.legend(frameon=False, fontsize=8, labelcolor=COLORS["ink2"], **kw)
    for t in leg.get_texts():
        t.set_color(COLORS["ink2"])


# ================================================================================================ (a) heatmaps
def heatmap(values, speeds: Sequence[int], sizes: Sequence[float], ax=None, title: str = "", vmax: float | None = None,
            annotate: bool = True, gamma: float = 0.5, cbar: bool = True) -> Figure:
    """One N x size heatmap of ``values[i_speed, j_size]`` (NaN = not evaluated); sqrt-compressed single-hue
    ramp so a 2 % cell is still readable next to an 85 % one, values printed in the cells."""
    v = np.asarray(values, float)
    if v.shape != (len(speeds), len(sizes)):
        raise ValueError(f"values must be (len(speeds), len(sizes)) = {(len(speeds), len(sizes))}, got {v.shape}")
    if ax is None:
        fig, ax = plt.subplots(figsize=(1.1 * len(sizes) + 1.6, 0.8 * len(speeds) + 1.2), dpi=120)
    else:
        fig = ax.figure
    vmax = float(np.nanmax(v)) if vmax is None and np.isfinite(v).any() else (vmax or 1.0)
    vmax = max(vmax, 1e-6)
    norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=vmax)
    masked = np.ma.masked_invalid(v)
    cmap = BLUES.with_extremes(bad="#eeeeea")
    im = ax.imshow(masked, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(sizes)), [f"{s:g}" for s in sizes])
    ax.set_yticks(range(len(speeds)), [str(s) for s in speeds])
    ax.set_xlabel("size %")
    ax.set_ylabel("speed N")
    ax.set_title(title, fontsize=9)
    ax.set_facecolor(COLORS["surface"])
    ax.tick_params(colors=COLORS["muted"], labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False)
    if annotate:
        for i in range(len(speeds)):
            for j in range(len(sizes)):
                if np.isfinite(v[i, j]):
                    dark = norm(v[i, j]) > 0.55
                    ax.text(j, i, f"{v[i, j]:.1f}", ha="center", va="center", fontsize=8,
                            color="#ffffff" if dark else COLORS["ink"])
    if cbar:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("mean Error %", color=COLORS["ink2"], fontsize=8)
        cb.ax.tick_params(colors=COLORS["muted"], labelsize=7)
        cb.outline.set_visible(False)
    return fig


def heatmap_grid(table: Mapping[tuple[str, str], np.ndarray], profiles: Sequence[str], methods: Sequence[str],
                 speeds: Sequence[int], sizes: Sequence[float], vmax: float | None = None,
                 title: str = "mean Error % per cell") -> Figure:
    """Rows = profiles, columns = methods; ``table[(profile, method)]`` is a (len(speeds), len(sizes)) array
    (missing entries are drawn empty).  One shared colour scale."""
    n_r, n_c = max(len(profiles), 1), max(len(methods), 1)
    fig, axes = plt.subplots(n_r, n_c, figsize=(2.0 * n_c + 1.5, 1.6 * n_r + 1.0), dpi=120, squeeze=False)
    all_v = [np.asarray(v, float) for v in table.values()]
    if vmax is None:
        finite = np.concatenate([v[np.isfinite(v)] for v in all_v]) if all_v else np.array([1.0])
        vmax = float(finite.max()) if finite.size else 1.0
    for i, p in enumerate(profiles):
        for j, m in enumerate(methods):
            ax = axes[i][j]
            v = table.get((p, m))
            if v is None:
                v = np.full((len(speeds), len(sizes)), np.nan)
            heatmap(v, speeds, sizes, ax=ax, title=f"{m} · {p}", vmax=vmax, cbar=False)
            if j > 0:
                ax.set_ylabel("")
            if i < n_r - 1:
                ax.set_xlabel("")
    sm = plt.cm.ScalarMappable(cmap=BLUES, norm=PowerNorm(gamma=0.5, vmin=0.0, vmax=vmax))
    cb = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
    cb.set_label("mean Error %", color=COLORS["ink2"], fontsize=8)
    cb.ax.tick_params(colors=COLORS["muted"], labelsize=7)
    cb.outline.set_visible(False)
    fig.suptitle(title, fontsize=10, color=COLORS["ink"])
    return fig


# ================================================================================================ (b) overlay
def trajectory_overlay(true_xy, pkt_xy, cmd_xy, flagged=None, offset: float = 0.0, title: str = "",
                       box_half: float | None = None) -> Figure:
    """One path in the pane.  ``true_xy`` (n, 2): true green top-left per scored tick; ``pkt_xy`` (m, 2): the
    stale snapshot green the client acted on at each command; ``cmd_xy`` (m, 2): the commands (blue top-left);
    ``flagged`` bool (n,) marks the scored ticks that were flagged.  ``offset`` (= Sg - 20) shifts the greens
    into the blue's target frame so an on-target command lies on the green curve; ``box_half`` (= 2T) draws the
    tolerance box around a few true positions."""
    t = np.asarray(true_xy, float) + offset
    p = np.asarray(pkt_xy, float) + offset
    c = np.asarray(cmd_xy, float)
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=120)
    _style(ax)
    ax.plot(t[:, 0], t[:, 1], color=COLORS["green"], lw=2.0, label="true green (per tick)", zorder=3)
    if len(p):
        ax.plot(p[:, 0], p[:, 1], color=COLORS["aqua"], lw=0, marker="o", ms=3.5, alpha=0.7,
                label="packet green (stale, at each command)", zorder=2)
    if len(c):
        ax.plot(c[:, 0], c[:, 1], color=COLORS["blue"], lw=1.2, marker=".", ms=4, alpha=0.9,
                label="blue commands", zorder=4)
    if flagged is not None:
        f = np.asarray(flagged, bool)
        if f.any():
            ax.plot(t[f, 0], t[f, 1], ls="none", marker="x", ms=6, mew=1.5, color=COLORS["red"],
                    label=f"flagged ticks ({int(f.sum())})", zorder=5)
    if box_half is not None and len(t):
        for k in np.linspace(0, len(t) - 1, min(6, len(t))).astype(int):
            ax.add_patch(plt.Rectangle((t[k, 0] - box_half, t[k, 1] - box_half), 2 * box_half, 2 * box_half,
                                       fill=False, ec=COLORS["green"], lw=0.6, alpha=0.5, zorder=1))
    ax.invert_yaxis()  # screen coordinates
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    ax.set_title(title, fontsize=9)
    _legend(ax, loc="best")
    return fig


# ================================================================================================ (c) error vs time
def error_vs_time(series: Mapping[str, tuple[np.ndarray, np.ndarray]], flags: Mapping[str, np.ndarray] | None = None,
                  junctions_ms: Sequence[float] = (), threshold: float = 1.0, title: str = "",
                  xlim: tuple[float, float] | None = None, ylim: float | None = None) -> Figure:
    """``series[name] = (t_ms, err_tol)`` with err_tol = |error| / (2T) (>= 1 -> flagged); ``flags[name]`` bool
    of the same length marks flagged ticks.  Dashed verticals at ``junctions_ms`` (path boundaries)."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=120)
    _style(ax)
    for k, (name, (t, e)) in enumerate(series.items()):
        t = np.asarray(t, float)
        e = np.asarray(e, float)
        col = SERIES[k % len(SERIES)]
        ax.plot(t, e, color=col, lw=1.5, label=name, zorder=3)
        if flags is not None and name in flags:
            f = np.asarray(flags[name], bool)
            if f.any():
                ax.plot(t[f], e[f], ls="none", marker="o", ms=4, color=col, mec=COLORS["red"], mew=1.2,
                        label=f"{name}: flagged ({int(f.sum())})", zorder=4)
    ax.axhline(threshold, color=COLORS["red"], lw=1.0, ls=":", label="box edge (|err| = 2T)", zorder=2)
    for j, tj in enumerate(junctions_ms):
        ax.axvline(tj, color=COLORS["muted"], lw=1.0, ls="--", label="junction" if j == 0 else None, zorder=1)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(0, ylim)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("|error| / 2T")
    ax.set_title(title, fontsize=9)
    _legend(ax, loc="upper right", ncol=2)
    return fig


# ================================================================================================ (d) delay
def delay_trace(t_hat_ms, d_hat_ms, t_cmd_ms, d_true_ms, junctions_ms: Sequence[float] = (), title: str = "",
                xlim: tuple[float, float] | None = None) -> Figure:
    """The controller's delay estimate d-hat (line) against the true send -> apply delay of every command
    (markers), both in ms over client time."""
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=120)
    _style(ax)
    tc, dt = np.asarray(t_cmd_ms, float), np.asarray(d_true_ms, float)
    if tc.size:
        ax.plot(tc, dt, ls="none", marker=".", ms=4, color=COLORS["orange"], alpha=0.8,
                label=f"true delay per command (mean {np.nanmean(dt):.1f} ms)", zorder=2)
    th, dh = np.asarray(t_hat_ms, float), np.asarray(d_hat_ms, float)
    if th.size:
        ok = np.isfinite(dh)
        ax.plot(th[ok], dh[ok], color=COLORS["blue"], lw=1.8, label=f"d-hat (mean {np.nanmean(dh):.1f} ms)", zorder=3)
    for j, tj in enumerate(junctions_ms):
        ax.axvline(tj, color=COLORS["muted"], lw=1.0, ls="--", label="junction" if j == 0 else None, zorder=1)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("delay (ms)")
    ax.set_title(title, fontsize=9)
    _legend(ax, loc="upper right")
    return fig


# ================================================================================================ (e) training
def training_curves(curves: Mapping[str, tuple[np.ndarray, np.ndarray]], base_mean: float | None = None,
                    base_label: str = "base", title: str = "", ylabel: str = "eval mean Error %") -> Figure:
    """``curves[label] = (steps, eval_mean)`` per run; ``base_mean`` draws the base controller as a horizontal
    reference (the residual's step-0 value)."""
    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=120)
    _style(ax)
    for k, (label, (s, m)) in enumerate(curves.items()):
        ax.plot(np.asarray(s, float), np.asarray(m, float), color=SERIES[k % len(SERIES)], lw=1.8, marker=".",
                ms=4, label=label, zorder=3)
    if base_mean is not None and np.isfinite(base_mean):
        ax.axhline(base_mean, color=COLORS["ink2"], lw=1.2, ls="--", label=f"{base_label} ({base_mean:.2f} %)",
                   zorder=2)
    ax.set_xlabel("env steps")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 3))
    _legend(ax, loc="best")
    return fig
