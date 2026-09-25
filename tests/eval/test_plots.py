"""Every plotting function accepts plain arrays and returns a matplotlib Figure (Agg)."""
from __future__ import annotations

import numpy as np
import pytest
from matplotlib.figure import Figure

from chase.eval import plots


def test_heatmap_and_grid_return_figures(tmp_path) -> None:
    speeds, sizes = [100, 200, 500], [10.0, 50.0]
    v = np.array([[7.6, 1.2], [2.0, np.nan], [85.0, 2.1]])
    fig = plots.heatmap(v, speeds, sizes, title="lead")
    assert isinstance(fig, Figure)
    table = {("nominal", "lead"): v, ("harsh", "lead"): v * 1.5, ("nominal", "oracle"): np.zeros_like(v)}
    fig = plots.heatmap_grid(table, ["nominal", "harsh"], ["lead", "oracle"], speeds, sizes)
    assert isinstance(fig, Figure) and len(fig.axes) >= 4
    fig.savefig(tmp_path / "h.png")
    assert (tmp_path / "h.png").stat().st_size > 0
    with pytest.raises(ValueError):
        plots.heatmap(np.zeros((2, 2)), speeds, sizes)


def test_trajectory_overlay_returns_figure() -> None:
    t = np.linspace(0, 2 * np.pi, 50)
    true_xy = np.stack([300 + 100 * np.cos(t), 300 + 80 * np.sin(t)], 1)
    pkt_xy = true_xy[::5] - 3.0
    cmd_xy = true_xy[::5] + 8.0
    flagged = np.zeros(50, bool)
    flagged[[3, 4, 20]] = True
    fig = plots.trajectory_overlay(true_xy, pkt_xy, cmd_xy, flagged, offset=8.0, box_half=18.8, title="t")
    assert isinstance(fig, Figure)
    assert fig.axes[0].yaxis_inverted()
    fig = plots.trajectory_overlay(true_xy, np.empty((0, 2)), np.empty((0, 2)))  # no commands yet
    assert isinstance(fig, Figure)


def test_error_vs_time_and_delay_trace_return_figures() -> None:
    t = np.arange(0, 600, 5.5)
    e1 = 0.3 + 0.9 * np.exp(-((t - 200) / 40) ** 2)
    e2 = e1 * 0.7
    fig = plots.error_vs_time({"base": (t, e1), "residual": (t, e2)}, {"base": e1 > 1.0, "residual": e2 > 1.0},
                              junctions_ms=[200.0], xlim=(0, 600), ylim=2.0)
    assert isinstance(fig, Figure)
    fig = plots.delay_trace(t, np.where(t < 50, np.nan, 6.0 + 0.1 * np.sin(t)), t[::3], 6.2 + np.zeros(t[::3].size),
                            junctions_ms=[200.0])
    assert isinstance(fig, Figure)
    fig = plots.delay_trace([], [], [], [])
    assert isinstance(fig, Figure)


def test_training_curves_returns_figure() -> None:
    steps = np.array([1e4, 2e4, 3e4])
    fig = plots.training_curves({"seed0": (steps, [2.2, 2.0, 1.9]), "seed1": (steps, [2.3, 2.1, 2.0])},
                                base_mean=2.24, base_label="lead")
    assert isinstance(fig, Figure)
    assert len(fig.axes[0].get_lines()) == 3  # two runs + the base line
