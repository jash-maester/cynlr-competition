# 06 — Evaluation Protocol

## Primary metric
**Error % per path**, computed the way the app computes it (`Err_cnt / Total Counts`, as in SPEC). Reported as:
- mean Error % across paths
- **pass rate:** the fraction of paths with Error % < 1 %
- p95 Error % (tail behaviour)

Secondary: mean and max |error|/tol, the share of errors within ±3 ticks of a junction, and inference latency.

## Test grid (held-out seeds; 200 paths per cell)

| Axis | Values |
|---|---|
| Speed N | 100, 200, 300, 500 |
| Size % | 10, 25, 50, 100 |
| Timing profile | ideal, nominal, vm, harsh, ood |

**Headline cell:** N = 100, size = 10, profile = nominal (the hardest official setting).

## Methods compared
B0–B6 and S (classical), A1 pure SAC, A2 residual SAC, A3 delay-aware SAC (+ ablations from 05).

## Protocol
- Seeds: training seeds 0–9999, eval seeds 100000+ (never seen in training). 3 training seeds per learned agent;
  report mean ± std.
- Frozen observation normaliser and deterministic policy at eval.
- Same packets, same timing realisation for every method in a cell (common random numbers), so the comparisons are paired.
- Bootstrap 95 % confidence intervals on pass rate.

## Deliverables
- `reports/results.md`: tables per profile, heatmaps (N × size) per method, a junction error analysis,
  latency budget.
- Plots: trajectory overlays (green / blue / command), error over time with the flags, the d̂ trace.
- The eventual Windows table (08) next to the simulator table: the sim-to-real gap.
