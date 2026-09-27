# 12: Speed × size sweep on the live app (plan)

**Goal.** Map how the current agent performs across the app's whole setting space: the GUI grid of speeds
100–500 in steps of 50 (9 values) and sizes 10–100 % in steps of 10 (10 values), 90 cells. The agent is SAC with
the feed-forward lead, the exploration schedule (T = 10 s) and the echo prior. The sweep runs with our own runner,
CSV files and report; no W&B.

## How a cell is set

1. The actor sends 'C' (speed, size).
2. The operator task CynLR-ClickSpeed clicks once into the speed field.
   - The app applies a speed to the green's pace only on a mouse event on that control.
   - Verified 27 Sep: value 301 plus the click → pace 84 px/s (predicted ~80).
3. The measured pace of every cell is checked against the expected ~24 000 / speed px/s. A cell whose pace does not
   match is flagged, so a failed click cannot pass silently.

## Design

**One continuous run walks the grid.**
- The agent keeps learning across cells, as it would in deployment.
- Checkpoints every 15 min; the supervisor restarts crashed children, and the schedule clock survives restarts.

**Per cell, 3.5 min:**

| Phase | Length | Purpose |
|---|---|---|
| Settle / adapt | 30 s | Recovery after the change; reported separately as the cell's adaptation time |
| Train (policy with exploration) | 90 s | |
| Eval (deterministic policy) | 60 s | The cell's main number |
| Echo control (plain copying) | 30 s | Reference: what learning adds |

**Order and repeats.**
- Cells are visited in a random order with a fixed seed. Neighbouring cells in time are then not neighbouring settings, and learning progress over the night is not confounded with speed or size.
- Anchor cells repeated at the start, middle and end, (200, 50) and (500, 50), measure drift.

**The agent is told each cell's settings (informed).** On each 'C' the actor updates:
- the size offset, S_g − 20;
- the reward's 2T;
- the speed/size state features;
- the exploration cap, 2T/10.

The informed sweep measures capability. A blind variant, where the settings are withheld and the agent must infer
them from the flags, measures adaptability; it is sweep 2 below.

## Metrics per cell

All metrics are TCP-only, from the packet/command logs.
- Error % under eval, train and echo, and the learning gain (echo − eval).
- Adaptation: seconds and decisions until the 10 s hit rate reaches 90 % of the cell's settled eval level.
- The measured green pace, and the lag τ and tolerance 2T fitted from the flags (identification check).
- Misses by green speed band.

## Outputs

- **Heatmaps (speed × size):** eval error, echo error, learning gain, adaptation time, measured pace.
- **Tables** and the LaTeX/PDF section: `reports/SWEEP.md` and a sweep chapter in the report.

## Stages, recommended

| Stage | Grid | Duration |
|---|---|---|
| **A. Coarse** | speeds 100/200/300/400/500 × sizes 10/30/50/70/100 = 25 cells + 4 anchors | ≈ 1 h 45 min |
| **B. Full** | 9 × 10 = 90 cells + 6 anchors (can run overnight) | ≈ 5 h 40 min |
| **C. Blind** | subset (e.g. the coarse grid), settings withheld from the agent: the online-adaptability map | ≈ 1 h 45 min |

## Build

About 45 min, and cells are driven by the existing perturbation schedule.
1. An "inform" flag for config changes in the actor, updating the offset, 2T, features and cap.
2. The speed click after each in-run 'C'.
3. A grid schedule generator: order, phases, anchors.
4. The sweep report: per-cell metrics, heatmaps, LaTeX table.
5. Tests against the stub.

## Known limits

- **Speed 500 at size 10–30** has a tolerance of 0.8–2.4 px. Near-total error there is a finding about the task, not a bug.
- **The click harness assumes the app window stays where it is.** The pace check flags any cell where the click failed.
- **Random paths make 60 s evals noisy (±5 points seen).** Repeats of the anchor cells give the spread.
