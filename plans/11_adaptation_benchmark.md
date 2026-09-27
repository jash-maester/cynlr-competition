# 11: Adaptation benchmark on the live app (plan)

**Goal.** Restart the online SAC run and collect about 1 h of metrics on the live app (the large-pane launch, box x ≤ 1213, y ≤ 802). Measure three things:

1. The **overall error rate**.
2. **How fast the loop recovers** after it misses.
3. **How fast SAC adapts** when conditions change.

Perturbations are injected on purpose, including from the first minutes, so the policy learns under disturbance from the start.

## Where we are (exp7_prior)

| Fact | Value |
|---|---|
| Hit rate, echo + small noise (±3.5 px) | ~100 % (reaching 99.9–100 % per 30 s window) |
| Hit rate, first 30 s after a probe (64 far commands) | 74–88 %: the probe backs up the app |
| Hit tolerance at size 50 / speed 200 | 2T = 37.6 px |
| Loop timing | ~62 packets/s; ~25 decisions/s (one per green snapshot) |
| Learner rate | ~48 updates/s |

The first two points matter for the plan:

- Tracking is near-perfect when nothing disturbs it. The interesting questions are recovery and adaptation, and the test must create the disturbances.
- The probe is itself a disturbance. For this app launch the box is known, so the benchmark run starts from it and skips the probe. A HOLD timeout still re-probes.

## Metrics (all from the logged packets and commands, no screen)

- **Error % (app-equivalent).** Share of packets with ex or ey set. Reported for the whole run, per phase, and as a rolling 10 s / 1 min series.
- **Miss episode.** A maximal run of error packets. For each episode, record:
  - duration in ms, packets and decisions ("cycles");
  - onset cause (perturbation, probe, HOLD, or none).
- **Time to reacquire.** From the first error packet to the first of 5 consecutive hit packets. Reported as p50/p90/p99 in ms and in decisions.
- **Adaptation time** (persistent shifts only), from the change onset:
  - hit rate in 5 s bins;
  - time and decisions until the rolling hit rate first reaches 90 % of the pre-shift baseline;
  - learner updates in that span;
  - comparison with an echo control, which cannot adapt.
- **Tracking error.** |g − b| per axis after removing the size offset, against 2T.
- **Command lag.** Age of the command the app displays (the matching method from the 17:30 log analysis).

## Perturbations (new `chase/online/perturb.py`, driven by a `perturb:` config schedule)

All perturbations act on the command after the policy and before the box clip, so the agent does not see them directly. Each start and end is written to events.jsonl for exact alignment.

| Type | What it does | Tests | Parameters |
|---|---|---|---|
| **kick** | Adds a fixed offset for a short time, forcing a miss, then removes it | Fast recovery of the loop | 60–90 px, random direction, 250 ms |
| **bias** | Adds a constant offset for a whole block | Slow adaptation: SAC must learn a ≈ −bias | 30 px (misses happen, and compensation fits inside a_max 40), one axis at a time, ± |
| **jitter** | Gaussian noise on each command | Robustness | σ 8–12 px |
| **delay** | Acts on a green snapshot d ms older | Adaptation: the needed lead changes | d = 40 / 80 ms |
| **setting change** | A 'C' command changes the app's speed / size | Adapting to a new scenario (the app's own knob) | speed 200 → 300 → 150; size 50 → 30 → 70 |

**Code change for setting changes.** When a 'C' command is sent, the actor must update the size offset, the reward's 2T and the speed/size features. Today these are fixed at start-up.

**Excluded.** Dropouts longer than 30 ms: the app resets the blue to (0, 0).

## Protocol: two arms of ~35 min each, back to back, same app launch

- **Arm A, `adapt_A_clean`: no early injection.** 0–10 min clean training, then the benchmark block (10–35 min).
- **Arm B, `adapt_B_early`: injection from the start.** 0–10 min early curriculum (random kicks every 5–10 s, alternating 60 s bias blocks of ±20 px, jitter bursts), then the same benchmark block.

**Benchmark block (identical in both arms, deterministic seed):**

1. **Kicks**: every 8 s for 3 min (~22 events).
2. **bias +30 x**: train for 3 min, then 1 min echo control.
3. **bias −30 y**: train for 3 min, then 1 min echo control.
4. **delay 80 ms**: train for 3 min, then 1 min echo control.
5. **jitter σ 10 px**: 2 min.
6. **speed 300**: 3 min. **size 30**: 3 min.
7. Back to speed 200 and size 50.

Eval windows (deterministic) stay in the schedule; they are logged separately.

**Question the arms answer.** Does injecting from the start shorten reacquire and adaptation times in the benchmark block, compared with clean training? Arms are ~35 min rather than 1 h each to fit the "1 h or so". The cost is that neither arm's learner is mature.

## Deliverables

1. `chase/online/perturb.py`, the actor hooks (perturbation plus the setting-change updates), and tests against the stub.
2. `scripts/online_adapt_report.py`. It reads a run's log, packets, commands and events and writes:
   - `reports/ADAPTATION_BENCHMARK.md`;
   - figures of recovery curves aligned to each perturbation onset;
   - the tables: overall Error %, reacquire p50/p90/p99 in ms and cycles, time to 90 % per condition, and arm A vs B.
3. The two runs on the laptop.

## Timeline

| Step | Time |
|---|---|
| Build and test | ~45–60 min |
| Arm A | 35 min |
| Arm B | 35 min |
| Report | ~15 min |

## Risks

- **Setting changes are visible and persistent.** The 'C' command moves the speed/size sliders in the app window. The run restores 200 / 50 at the end.
- **Kicks could back up the app.** They stay inside the box, and the snapshot gate keeps the command change rate low, so a backlog is not expected.
- **Adaptation to bias may be slow.** Updates stay capped by the transition rate (UTD 1). A 3 min block may show partial adaptation only; we report whatever the curves show.
