# Overnight online SAC run: operator log

All measurements come from the TCP stream only (bytes 8–15 = |green_snapshot − blue|).
Screenshots were used only to look at the desktop; nothing in the code uses them.

## 2026-09-26 04:38: app restarted once (CynLR-LaunchApp task, default window size)

- **Idle stream** (no commands sent):
  - 59 packets/s; 17 green snapshots/s.
  - Green range: x 572–1088 in earlier sessions, x 672–1073 over this 10 s window; y 77–661.
- **Fixed in-range points are applied 100 %**: (100,100), (250,250), (300,300), (400,400), (520,300), (300,560).
- **Command limit for this launch**: x ≤ 595 and y ≤ 688.
  - The app clips a command to this box; it does not reject it. A command of (600,300) puts the blue at (595,300).
  - The limit is read from the blue candidate g ± d, which stays constant while the command varies past it.
  - Repeated probes gave x = 595 every time. The y value is 688 from one clean probe; a later probe was ambiguous.
  - Maximizing the window did not change it (the limit is fixed at app start, as the block diagram shows).
- **Cost of out-of-range commands**:
  - About 1 s of them (~125 commands) drops the stream to ~25 packets/s.
  - For the next 1–3 s, even in-range commands are not applied (backlog in the command loop).
  - Six far commands disturb the app for about 1 s.
- **Consequence**:
  - The ideal blue is g + (Sg − 20) = g + 8 at size 50. So the green is reachable only while x ≤ ~587.
  - The green spends most of its time at x > 600.
  - The overnight agent therefore (a) never commands outside the measured box and (b) reports the hit rate separately for reachable and unreachable packets.
  - The Error % shown in the app window also counts the unreachable stretches.

## 05:24: overnight run launched (scheduled task CynLR-Overnight, interactive session, RunLevel Highest)

- **Command**: `scripts/online_run.py --hours 9.5 --run overnight`. The ReachProbe found x_hi 593 and y_hi 686 (the clamp minus the 2 px margin), consistent with the manual probe.
- **First 5 min**:
  - ~95 packets/s and 124 commands/s.
  - Applied 70–80 %; verified 40–45 %.
  - A short HOLD (~1 s) every 10–20 s, each recovering.
  - 92 % of commands were clipped to the box; the green is mostly at x > 593.
- **Learner problem**: only 12.6 updates/s while using two full cores. The laptop CPU (Ryzen 5 3450U, 2.1 GHz, Balanced plan) runs a 256×256 matmul in 1.6 ms, against 32 µs on the Mac.
  - Benchmark, updates/s: [256,256] 17 · [128,128] 34 · [64,64] with batch 128 49.
- **Also changed**: `powercfg /change standby-timeout-ac 0` and `standby-timeout-dc 0` were set before launch, so the laptop cannot sleep. This is a system setting the user may want restored. The actor also calls SetThreadExecutionState.

## 05:30: relaunched as `overnight2` with `--set "sac.hidden=[128,128]" --hours 9.3`

- The first run (`runs/online/overnight`, 5.5 min, 34k transitions) was stopped cleanly through its STOP file and is kept on disk.
- Reason for the relaunch: it doubles the update rate this early in the night. Checkpoints with the old architecture could not have been resumed, and none existed yet.

## 05:35–05:43: learner threads; what slows the app

- **Learner on one thread**: `torch_threads` 2 → 1 in `runs/online/overnight2/config.yaml`.
  - I killed the learner process; the supervisor restarted it (restarts = 1), reingested 34.5k transitions and resumed learning.
  - With one thread the learner runs faster: **48 updates/s** (39 with two).
- **The app's packet rate follows our command stream, not the learner's CPU use**:

  | Actor mode | Commands/s | Packets/s |
  |---|---|---|
  | echo (first minute) | 124, smooth | ~100 |
  | train | 124, changing | ~62 |
  | HOLD (one fixed command every 16 ms) | 62 | ~85–90 |

- **Checked and ruled out**: commands at the low edge (28), at 0.4 % of commands.
- **Live state**: in train mode the app applies 45–65 % of commands. HOLD triggers ~4×/min and each one recovers in about 1 s.
- **Reachability**: 93–100 % of packets had the ideal blue outside the measured box (x_hi 593), so the overall hit rate stays near 0 whatever the policy does. The reachable-packet hit rate is the number to read in the morning.

## 06:44: hourly check (74 min into overnight2)

- **Processes**: actor and learner both alive.
  - Actor: 0 restarts.
  - Learner: the 1 deliberate restart only.
  - 0 exceptions, 0 reconnects, 419 weight reloads, 2 probes (both at start).
- **Outputs**:
  - Hourly session logs rotated at 05:30 and 06:30.
  - Checkpoints every 15 min (43k → 173k updates).
- **Actor**:
  - 290k packets and 530k commands; 168k verified transitions.
  - Train windows: ~62–67 packets/s, 60–70 % applied.
  - 241 HOLDs so far (~3/min), all recovered.
- **Learner**: ~48 updates/s, 197k updates.
  - Critic loss 0.14, α ≈ 0.008, Q ≈ −8.1.
  - Q ≈ −8.1 is consistent with the reward being almost always −1 (miss).
- **Reachability is the binding constraint**: only **5,253 of 290,815 packets (1.8 %)** had the ideal blue inside the box.
  - Eval windows with any reachable packets hit 35.9 % (05:51, n = 39) and 36.4 % (06:10, n = 22). The other eval and echo windows had no reachable packets at all.
  - The reachable-hit numbers rest on tens of packets per window, so no conclusion about the policy is possible yet.
- **Action**: none. Nothing is dead.

## 07:45: hourly check (2 h 15 min into overnight2)

- **Processes**: actor and learner alive.
  - Actor: 0 restarts.
  - Learner: the 1 deliberate restart only.
  - 0 exceptions, 0 reconnects, 2 probes (start only), 771 weight reloads.
- **Outputs**:
  - Log rotation at 05:30, 06:30 and 07:30.
  - Latest checkpoint 07:35 (346k updates).
- **Actor**: 528k packets; 312k verified transitions; ~61–67 packets/s and 63–69 % applied in train mode.
  - 431 HOLDs in total, all recovered.
- **Learner**: ~47 updates/s, 374k updates.
  - Critic loss 0.125, α ≈ 0.006, Q ≈ −7.96.
- **Reachable packets**: 10,087 of 528,395 (1.9 %).
- **Signal worth noting (not a fix)**: on reachable packets, pooled over all windows so far, the echo baseline beats the learned policy.

  | Policy | Reachable packets | Hit rate |
  |---|---|---|
  | Echo | ~338 | ~75 % |
  | Eval (deterministic) | ~600 | ~26 % |

  - Likely cause: ~98 % of the training transitions are at the box edge with reward −1 whatever the action. The critic's gradient there says nothing about the offset that works when the green is reachable, and the policy is shared across both regimes.
  - Candidate follow-up for the morning, not applied tonight: sample reachable transitions preferentially (or train only on them). The `unreachable` tag is already stored per transition.

## 08:46: hourly check (3 h 16 min into overnight2)

- **Processes**: actor and learner alive.
  - Actor: 0 restarts.
  - Learner: the 1 deliberate restart only.
  - 0 exceptions, 0 reconnects, 2 probes (start only), 1,120 weight reloads.
- **Outputs**:
  - Log rotation at 05:30, 06:30, 07:30 and 08:30.
  - Latest checkpoint 08:35 (518k updates).
- **Actor**: 765k packets; 463k verified transitions; ~64 packets/s and 64–69 % applied.
  - 620 HOLDs in total, all recovered.
- **Learner**: ~48 updates/s, 549k updates.
  - Critic loss 0.071 (falling), α ≈ 0.0027, Q ≈ −7.75.
- **Reachable packets**: 14,319 of 765,550 (1.9 %).
- **Pooled hit rate on reachable packets, whole run**:

  | Mode | Reachable packets | Hit rate |
  |---|---|---|
  | Echo | 408 | 67.2 % |
  | Eval (deterministic) | 810 | 30.2 % |
  | Train (with exploration) | 4,850 | 34.7 % |

  - Eval since 07:40: 42.9 % (n = 210). Rising, but still below echo.
- **Action**: none. Nothing is dead.

## Hourly check at elapsed 15,432 s (4 h 17 min into overnight2)

- **Processes**: actor and learner alive.
  - Actor: 0 restarts.
  - Learner: the 1 deliberate restart only.
  - 0 exceptions, 0 reconnects, 2 probes, 1,469 weight reloads.
- **The laptop's wall clock jumped ~+7 h between checks.** It read 08:46 at elapsed 11,777 s and 16:47 at elapsed 15,432 s; that is probably a time-zone or NTP correction.
  - The run is unaffected: its schedule and stop time use `time.monotonic()`.
  - Wall-clock names are now shifted: the log directory after `20260926_083001` is `20260926_163001`, and the latest checkpoint is stamped 16:35 (690k updates). Read later entries in elapsed time.
- **Actor**: 1.00M packets; 613k verified transitions; ~61 packets/s and 63–65 % applied.
  - 805 HOLDs in total, all recovered.
- **Learner**: ~48 updates/s, 723k updates.
  - Critic loss 0.065, α ≈ 0.0023, Q ≈ −7.73.
- **Reachable packets**: 18,955 of 1,002,679 (1.9 %).
- **Pooled hit rate on reachable packets**:

  | Mode | Whole run | Last hour |
  |---|---|---|
  | Eval (deterministic) | 34.6 % (n = 1,113) | 46.2 % (n = 303) |
  | Train (with exploration) | 36.0 % | 41.3 % |
  | Echo | 67.2 % (n = 408) | none |

  - Eval is still rising but still below echo. There was no echo window in the last hour; they come every 60 min of actor time.
- **Action**: none. Nothing is dead.

## Hourly check at elapsed 19,097 s (5 h 18 min; 4 h left)

- **Processes**: actor and learner alive.
  - Actor: 0 restarts.
  - Learner: the 1 deliberate restart only.
  - 0 exceptions, 0 reconnects, 2 probes, 1,820 weight reloads.
- **Outputs**: log rotation continues (`…_163001`, `…_173001`, on the shifted wall clock); latest checkpoint 862k updates.
- **Actor**: 1.24M packets; 774k verified transitions; ~65–68 packets/s and 69–73 % applied.
  - 984 HOLDs in total, all recovered.
- **Learner**: ~48 updates/s, 898k updates.
  - Critic loss 0.059, α ≈ 0.0023, Q ≈ −7.72.
- **Reachable packets**: 23,237 of 1,243,248 (1.9 %).
- **Pooled hit rate on reachable packets**:

  | Mode | Whole run | Last hour |
  |---|---|---|
  | Echo | 65.6 % (n = 483) | 57.3 % (n = 75) |
  | Eval (deterministic) | 35.3 % (n = 1,270) | 40.1 % (n = 157) |
  | Train (with exploration) | 35.5 % | 33.0 % |

  - The gap to echo persists, and eval has plateaued at around 40 %.
  - The morning recommendation stands: learn from reachable transitions only, or at least oversample them.
- **Action**: none. Nothing is dead.

## Hourly check at elapsed 22,751 s (6 h 19 min; 3 h left)

- **Processes**: actor and learner alive.
  - Actor: 0 restarts.
  - Learner: the 1 deliberate restart only.
  - 0 exceptions, 0 reconnects, 2 probes, 2,169 weight reloads.
- **Outputs**: log rotation continues (`…_183001`); latest checkpoint 1.03M updates.
- **Actor**: 1.48M packets; 928k verified transitions; ~62–65 packets/s and 64–69 % applied.
  - 1,193 HOLDs in total, all recovered.
- **Learner**: ~46 updates/s, 1.07M updates.
  - Critic loss 0.062, α ≈ 0.0022, Q ≈ −7.70.
  - Flat for ~2 h.
- **Reachable packets**: 28,255 of 1,481,095 (1.9 %).
- **Pooled hit rate on reachable packets**:

  | Mode | Whole run | Last hour |
  |---|---|---|
  | Echo | 66.1 % (n = 490) | 7 packets only |
  | Eval (deterministic) | 35.8 % (n = 1,479) | 38.8 % (n = 209) |
  | Train (with exploration) | 37.2 % | 43.3 % |

  - Plateau confirmed: eval has been at 35–45 % for 3 h, well below echo.
- **Action**: none. Nothing is dead.

## Morning review, then redeploy as `overnight3`

The user asked why the app's Error % is still ~100 %, and asked to train SAC offline on the collected data and redeploy.

### Why Error % is ~100 %

1. **Geometry.** Only ~1.9 % of packets had the ideal blue inside the command box (x ≤ 595 in this app launch; the green moves at x ≈ 572–1088). Error % counts every packet, so it cannot drop far below ~98 % in this launch, whatever the policy does.
2. **Our own command stream made the app lag in train mode.** This finding is new; it comes from lag matching on the 17:30 hourly log (233k packets, 428k commands).
   - For each packet I found the most recent command that explains bytes 8–15 on both axes, and measured its age. The age distribution for commands off the box edge:

     | Period | Median age of the command the app shows |
     |---|---|
     | Echo and eval windows (commands change only when the green snapshot changes, ~20 changes/s) | **9 ms** |
     | Train windows (exploration changes the command every 8 ms tick; y step median 7 px, p90 25 px) | **400–550 ms** |

   - The "applied 60–70 %" figure was inflated. Most commands sit at x = 593, and a lagging app still matches a constant command. On reachable transitions, only 181 of 4,337 (4 %) were applied within 150 ms, and 42 (1 %) were verified.

### Offline SAC on the collected data (`scripts/online_offline_train.py`)

- **Data**: 991k transitions (4,818 shards); 371k verified; **only 171 verified reachable**.
- **Result**: 60k updates on the Mac, 25 % of each batch from reachable rows.
  - On held-out reachable states the deterministic policy offset grows to **155–171 px**, against a limit of 150 px per axis (≈212 px diagonal).
  - The critic prefers this to echo (ΔQ = +0.16 to +0.25). That is the classic offline overestimation on actions the data barely covers.
  - Matched logged returns rest on 3–15 samples, so they are meaningless.
- **Not deployed.** It would push the blue far off the green exactly where the green is reachable.
  - The trainer stays for reuse once a run has clean reachable data. Warm-start its output via `learner.init_from`.

### Patch (commit c8e4293), deployed as `runs/online/overnight3` (10 h)

- **`action.decide: snapshot`**: a new policy action only when a new green snapshot arrives (or after 100 ms); the same command is re-sent every 16 ms in between. This matches the change rate the app sustained with ~9 ms lag in echo and eval.
- **`learner.reach_frac: 0.5`** (after `reach_min: 2000`): half of each batch comes from verified reachable transitions.
- **Actor starts from echo**: the zero-init last layer, i.e. no warm start.
- **Also changed**:
  - `sac.hidden: [128,128]` and `learner.torch_threads: 1` are now defaults.
  - The replay tracks `unreachable`.
  - `learner.init_from` offers a warm start.
- **Tests**: 26/26 online tests pass on the Mac and on the laptop.
- **Previous run**: `overnight2` stopped cleanly after ~7.9 h (1.07M+ updates). Its data is on disk and copied to `data/online/overnight2/` on the Mac.

## New experiment `exp4_bigpane`: app restarted with a large window (the user approved the restart)

- `overnight3` was stopped cleanly after ~12 min.
- **The limit is read at app start, not per connection.**
  - I maximized the running app's window (to 1936×1048) and opened a fresh TCP connection.
  - A command at x = 900 was still clipped to 595. The block diagram's pane size is read once at start-up (re/SPEC.md §1).
- **`Start-Process -WindowStyle Maximized` does not help**: LabVIEW applies it to its hidden root window. The front panel still opens at 1198×776 on the 1920×1080 screen.
- **What worked**: `C:\CynLR\launch_app_race.ps1`, run by the scheduled task CynLR-LaunchAppRace in the interactive session.
  - It restarts the app and polls the window list every 2 ms. The moment the window titled `MP_RL_problem.vi` appears (+1.38 s), it calls ShowWindow(SW_MAXIMIZE).
  - The window came up at 1818×892 before the app read its pane size.
- **Result**:
  - A held command at x = 900 is now applied 100 %.
  - ReachProbe: x_hi = 1213 (clamp 1215), against 593 before. The green's x range (≈572–1088) is now fully reachable.
  - The y probe was ambiguous. It falls back to 560 and re-probes after 60 s.
  - This only changes the window size at launch. Screenshots were used to look at the desktop and are not part of any code.
- **Run**: `runs/online/exp4_bigpane`, 10 h, same config as `overnight3` (commit c8e4293).

## exp4–exp7: large-pane launch; noise and prior fixes; health check of `exp7_prior` at 522 s

**Runs since the large-pane launch** (the user watched the app window during these and reported what they saw):

- **`exp4_bigpane`** (a_max 150, init_log_std −1):
  - Echo tracked well (85 % overall, 100 % on reachable packets).
  - When training began, exploration of ±55 px pushed the blue around the green. The user saw it "rotating in and around the green".
- **`exp5_amax40`** (a_max 40): less jitter, still visible (±15 px).
- **`exp6_lownoise`** (init_log_std −2.4, ±3.5 px):
  - Before learning: 99–100 % hits.
  - Once the first weights loaded, the action spread jumped 0.09 → 0.69 (±28 px) and hits fell to 61 %. The user saw it "jittering all over the place".
- **`exp7_prior`** (`sac.prior_weight: 1.0`, actor loss += E|a|²; commit 87878ac):
  - After learning started, hits stay at 97.8–100 %.
  - The spread rose briefly to 0.25 and is decaying (0.13 at 20:41) as α falls.

**Health of `exp7_prior`**:
- Both children alive, 0 restarts, 0 exceptions, 0 HOLDs.
- 3 probes, all at start: x 1213; y ambiguous, then 802 on retry.
- 30k packets at ~57 packets/s; applied 100 %, verified 99–100 %.
- Learner: ~20 updates/s. This is capped by the transition rate: one decision per green snapshot, with utd 1.
- Critic loss 0.004, α 0.029.
- **Pooled hit rate**:

  | Mode | Packets | Hit rate |
  |---|---|---|
  | Train | 25,782 | 96.7 % |
  | Echo | 2,922 | 85.2 % |

- **Overall error: 6.7 %.** This includes the probe windows (≈0 % hit) and the first 30 s after each probe. The steady train windows are at 0–2 % error.

Next: the adaptation benchmark in plans/11 is waiting on the user's two decisions.

## Hourly check of `exp7_prior` at elapsed 4,175 s (1 h 10 min)

- **Processes**: both children alive, 0 restarts, 0 exceptions, 0 reconnects, 0 HOLDs.
  - Probes: 3, all at start.
  - Log rotation at `…_213241`; checkpoint at 65k updates (21:32).
- **Actor**: 237k packets at ~55–58 packets/s; applied ≈ 100 %, verified 99–100 %.
  - Action spread 0.09 (≈ ±3.6 px), the target-entropy level.
  - Mean offset ≈ −0.02 (≈ −0.8 px) on both axes.
- **Learner**: 76k updates at ~20 updates/s (capped by the transition rate).
  - Critic loss 0.003, α 0.017, entropy −2.00 (at target), Q ≈ −0.27.
- **Error % (app-equivalent: share of packets with an error flag)**:

  | Span | Train | Eval (deterministic) | Echo | All |
  |---|---|---|---|---|
  | Whole run | 0.66 % | 0.37 % | 7.06 % | **1.09 %** |
  | Last hour (after the start-up probes and settling) | 0.26 % | 0.37 % | 0.27 % | **0.27 %** |

  - **Below the challenge target of 1 % in steady state.** The whole-run figure carries the start-up probes and the 30 s after each.
  - Echo and the learned policy are statistically indistinguishable here. At this setting (size 50, speed 200, 2T = 37.6 px), with the app kept responsive, echo is already near-perfect. The learned policy's contribution so far is to stay there, not to beat it.
  - The adaptation benchmark (plans/11) is where the policy has to earn its keep.
- **Action**: none.

## Adaptation benchmark: arms A, C and B (27 Sep 2026, IST; the laptop clock reads 12 h 30 min earlier, Pacific)

**Arms** (all ended cleanly: 0 exceptions, 0 restarts, 0 HOLDs):
- A (clean start): 10:28–11:10.
- C (fast offset layer on): 11:10–11:52.
- B (perturbations from minute 1): 11:52–12:35.

**Full results**: `reports/ADAPTATION_BENCHMARK.md` and the PDF `reports/latex/live_sac_report.pdf`.

**Headlines**:
- **Kick recovery is immediate**: 30–31 ms median after the kick ends, in all arms.
- **Pace and tolerance** are confirmed from the logs by system identification (`scripts/sysid_lead.py`):
  - From A minute 10.5 onward, the green moved at the speed-100 pace (last slider mouse move). The 'C' speed writes change only the tolerance.
  - A's first half ran at 2T 48.8; C and B ran at 37.6.
- **Blind size and tolerance blocks** (the same in all arms):
  - B's deterministic policy beats echo by +6.8, +6.5 and +10.2 points, and re-adapts in 10, 12 and 117 s.
  - A: −3.2, +0.7 and +1.3.
  - C: +2.1, −19.9 and +5.7.
- **The fast layer (C)** cancels constant biases in 48 s (x) and 19 s (y). It fails the delay block: a constant offset cannot represent the direction-dependent lead.

## 27 Sep (IST, laptop clock now IST): fastest pace, baseline vs feed-forward lead

**Setup.** Speed field 101: the green moves at the speed-100 pace (the app applies the previous field value to the
pace). Tolerance 48.7 px; fitted 51 px on the baseline run.

| Run (IST) | Error overall | Train | Eval | Echo | Misses at green > 450 px/s (x / y) |
|---|---|---|---|---|---|
| fast101_base, 15:51–16:21 (current agent) | 4.93 % | 4.60 % | 4.20 % | 8.53 % | 6.2 % / 19.8 % |
| steady_lead, 16:21–16:51 (+ lead v·45 ms, explore T = 30 s) | **1.45 %** | **0.74 %** | **0.48 %** | 8.49 % | 1.8 % / 7.7 % |

- **Echo controls agree (8.5 % in both runs)**, so the two runs had comparable path difficulty. steady_lead even had more fast motion: 11.0 % of packets above 450 px/s, against 9.6 %.
- **The learned policy with lead is below the 1 % target at the fastest pace.** The overall figure includes the 3 minutes of echo control windows.
- **Exploration schedule:** k ranged 0.30–0.61, with 13 re-arms in 30 min. These were probably triggered by hard (fast) path stretches rather than real changes; the tuning runs follow.
- **Short gap between runs:** the runner pauses ~25 s between runs (15 s sleep plus start-up). With no commands, the app parks the blue at (0, 0).

## Exploration-decay tuning, 16:52–17:53 IST

**Setup.** Four 15-min runs with the lead on and a warm start from fast101_base. Blind 'C' size changes at 3, 6, 9 and 12 min: 100 (needed offset +28 px), 50, 10 (−22 px), 50. Script: `scripts/online_tune_report.py` (clock-anchored); results in `reports/tune_decay.json`.

| Schedule | Error | First 3 min | Size 100: t90 / settled | Size 10: t90 / settled | Re-arms | Median k |
|---|---|---|---|---|---|---|
| off (k = 1) | 4.30 % | 1.11 % | 15.0 s / 83.9 % | 0 / 90.7 % | – | 1.00 |
| **T = 10 s** | **3.60 %** | 0.90 % | **11.5 s / 92.1 %** | 28.5 s / **94.1 %** | 38 | 0.47 |
| T = 30 s | 4.08 % | 0.67 % | 37.0 s / 87.8 % | 0 / 94.3 % | 29 | 0.59 |
| T = 90 s | 4.20 % | 0.82 % | 13.5 s / 91.4 % | 0 / 92.9 % | 36 | 0.78 |

**Reading the results:**
- Every schedule beats "off" by 0.1–0.7 points; **T = 10 s is best** overall and in both hard blocks. The spread is small, though, and each setting had one run on random paths.
- **Two larger effects than T:**
  1. The change detector fires 29–38 times per 15 min: fast path stretches re-arm it, so k rarely reaches k_min. The re-arm threshold (rearm_drop 0.10) is the next knob.
  2. After a blind size change none of the runs settles back to its pre-change hit rate (84–94 % against 99 %) within 3 min. The missing piece is the size offset, not the noise. The constant-offset fast layer (adapt.py) now fits, because the lead handles the direction-dependent part; it is the next test.
- **t90 caveat:** t90 = 0 means the first 10 s were already within 90 % of the previous block's level. For size 10, which followed a well-recovered block, it measures "never dropped below 90 %".

**Chosen for the next runs:** T = 10 s.

## Small targets, from 17:57 IST

**Setup.** size_30 / size_20 / size_10, 15 min each, speed field 101. The size is sent with 'C' at connect and known to the agent (offset −3 / −9 / −14 px; 2T 47.1 / 46.3 / 45.5 px). Lead on, T = 10 s, warm start from steady_lead (135k updates).

**Small-target results (17:57–18:42 IST, all clean):**

| Run | Error | Train | Eval | Echo | Packets at green > 450 px/s | Fitted 2T (expected) |
|---|---|---|---|---|---|---|
| size 30 (16.8 px) | 1.90 % | 1.04 % | 1.08 % | 7.73 % | 13.3 % | 46 (47.1) |
| size 20 (11.2 px) | 2.15 % | 1.19 % | 1.42 % | 8.52 % | 13.7 % | 38 (46.3) |
| size 10 (5.6 px) | 2.20 % | 1.36 % | 1.08 % | 8.22 % | 14.2 % | 34 (45.5) |
| size 50 reference (steady_lead, 30 min) | 1.45 % | 0.74 % | 0.48 % | 8.49 % | 11.0 % | 42 |

- **Small targets hold at this pace.** The policy stays at 1.0–1.4 % against echo's 7.7–8.5 %. The remaining misses are again 64–69 % at green > 450 px/s (y axis ~8 %).
- The small-size runs had faster paths than the reference (13–14 % of packets above 450 px/s, against 11 %) and only 15 min each (the reference's first 15 min: ~1.7 %).
- **Ambiguity:** the fitted 2T drops with size (46, 38, 34), while the formula says 47, 46, 46. With misses this rare (~1.6 %) the lag–tolerance fit is poorly determined (τ drops alongside, 40 → 20 ms). It should be re-checked with a deliberate offset dither before it is trusted.

## Slow speeds and small targets (18:54–19:35 IST)

**Setup.** The speed is set with 'C' plus the CynLR-ClickSpeed operator click. Pace confirmed: 80–97 px/s at speed 301 and 48–65 px/s at 500. Lead on, T = 10 s. The runs had no echo windows: echo_at_start is ignored when echo_every_min is 0.

| Run | 2T (formula) | Fitted 2T / τ | Error | Train | Eval |
|---|---|---|---|---|---|
| speed 301, size 30 | 24.7 | 25 / 50 ms (99.8 %) | **0.74 %** | 0.67 % | 1.01 % |
| speed 301, size 10 | 23.1 | 23 / 30 ms (99.8 %) | **0.51 %** | 0.58 % | 0.22 % |
| speed 500, size 50 | 4.0 | 5 / 70 ms (83 %) | 82.95 % | 84.14 % | 77.88 % |
| speed 500, size 10 | 0.8 | ≈0 / – (88 %) | 99.36 % | 99.37 % | 99.35 % |

**Why speed 500 fails** (hit rate against the signed command error from the snapshot):
- At size 50 the hit rate peaks at 0 px error (82 % x, 72 % y) and halves by ±5 px, but the median |command error| is 5–6 px.
- **Cause 1, a bug:** in single-setting runs the exploration cap used the fallback tolerance (37.6 px, so a cap of 3.8 px) instead of the known 4 px (0.4 px). Fixed: the known tolerance is used when the run sets the app.
- **Cause 2:** the SAC offset's state-to-state variation (±2–3 px) is sized for 40–50 px tolerances. The residual range should scale with 2T.
- **Cause 3:** even at 0 px error, only 72–82 % hit. The ~50 ms old snapshot of a green moving ~2.5 px per snapshot needs a sub-pixel prediction of the live green: path reconstruction.
- At size 10 (0.8 px) the peak is ~10 %, near the limit of stale-snapshot tracking without a path model.

## Coarse sweep started 19:35:25 IST

sweep_coarse: 30 cells × 210 s, ends ~21:22 IST. Warm start from slow_500_s10 (155,892 updates); first cell 200 / 50; the speed click fired.

**Coarse sweep result (19:35–21:22 IST, clean; pace matched the expected value in all 30 cells).**
- **Speeds 100–400:** eval error ≤ 1 % in 20 of 22 grid cells, including size 10. The policy beats echo by up to 11 points where echo struggles (400/30, 100/10, 100/30, 100/100).
- **Speed 500:** echo often beats the policy (500/70: 46.6 % vs 5.7 %; 500/100: 16.0 % vs 3.9 %). Size 10 (2T 0.8 px) is lost by both.
- **500/50 improves with exposure:** eval error 66 % → 57 % → 28 % over three visits.
- **No drift:** the 200/50 anchors stayed at 0.15–0.29 %.
- **Full table and plots:** `reports/sweep_coarse.json`; figures `reports/latex/figs/sweep_coarse_*.png`; the sweep section of the PDF.

## Retention test, 21:42–22:00 IST

**Setup.** The final sweep agent was frozen: the learner made 0 updates and the counter stayed at 278,427. Deterministic eval ran 170 s per setting, then 30 s of echo.

| Setting | Frozen eval error | When first learned | Echo (same run) |
|---|---|---|---|
| 100 / 50 | 1.15 % | 0.48 % (steady_lead, 30 min), 1.82 % (sweep, 60 s) | 7.42 % |
| 200 / 10 | 0.15 % | 0.03 % (sweep) | 0.0 % |
| 301 / 10 | 0.13 % | 0.22 % (slow run), 0.0 % (sweep 300/10) | 0.0 % |
| 400 / 30 | 1.05 % | 0.87 % (sweep) | 4.67 % |
| 500 / 50 | 34.7 % | 77.9 % (slow run), then 66 → 57 → 28 % (sweep) | 73.5 % |

- **No meaningful forgetting.** Every setting is within the ±0.5–1 point spread of 1–3 min windows on random paths. 500/50 keeps most of its sweep gain (35 % vs 28 %; 78 % before) and beats echo by 39 points.
- **Minor ambiguity:** the measured pace ran 20–45 % above the rough 24000 / speed estimate in this run (e.g. 71 against 48 px/s at 500). In the sweep they matched. The cells here visit speeds in increasing order. A faster pace would make the task harder, not easier, so the frozen results are conservative.

## Campaign, from 22:37 IST: speed-500 row with and without the tolerance-scaled residual

**Setup.** Both runs warm-start from the coarse sweep's final agent. Same 5 cells (speed 500, sizes 10–100) and phases (30 s settle, 90 s train, 60 s eval, 30 s echo).
- **row500_base:** residual range 40 px; 22:37–22:56.
- **row500_scaled:** range min(40, 2T); 22:56–23:14.

| Size (2T) | Eval, full range | Eval, tol-scaled | Train, full → scaled | Echo (base / scaled run) |
|---|---|---|---|---|
| 10 (0.8 px) | 99.13 % | 96.74 % | 98.6 → 96.4 % | 99.4 / 99.1 % |
| 30 (2.4 px) | 76.93 % | **63.48 %** | 76.3 → 50.5 % | 89.3 / 72.0 % |
| 50 (4.0 px) | 32.98 % | **27.20 %** | 34.5 → 15.2 % | 62.5 / 35.5 % |
| 70 (5.6 px) | 29.18 % | **9.07 %** | 24.3 → 15.0 % | 20.1 / 49.4 % |
| 100 (8.0 px) | 3.91 % | **2.40 %** | 4.6 → 1.2 % | 27.2 / 11.7 % |

- **Scaling helps in every cell.** Eval error falls by 1.5–20 points and train error by 2–19 points; the policy beats echo in every cell (gains of 8–40 points).
- **Continued learning also helped the full-range base run:** 500/70 was 46.6 % in the sweep and is 29.2 % here.
- **Size 10 (0.8 px) stays out of reach** for any policy built on the stale snapshot.
- **The full grid (sweep_full, from 23:14:56) uses the tol-scaled residual.**

**Campaign end (28 Sep, IST).**
- **Runs:** sweep_full 23:14:56–04:48:35 and sweep_coarse_blind 04:48:50–06:35:11. Clean: 0 restarts, 0 exceptions, 0 HOLDs; every cell's speed click took effect (full-sweep pace ratio 0.86–1.25, median 1.04).
- **Full grid (informed, tol-scaled):**
  - Eval ≤ 1 % in 66 of 92 grid cells; median 0.24 % vs echo 1.33 %.
  - Speed-500 row 97.7 % (size 10) → 0.8 % (size 100).
  - Anchors: 200/50 0–0.67 %; 500/50 19–21 %.
  - Outliers: 400/60 9.2 %, 450/10 12.0 %, 450/100 18.8 %.
- **Blind coarse:**
  - Adapts where the unknown size-offset error is below 2T: 21 cells, median 2.9 %.
  - Fails where it exceeds 2T: 6 cells, ≈100 %.
  - Cause: the tolerance-scaled residual cannot reach a 22–28 px offset, and the hit-spread tolerance estimate freezes when hits vanish (15.1 px from 05:48).
  - Next: fast offset layer plus tol-scaled residual, and a tolerance estimate that relaxes upward.
- **Report:** reports/latex/live_sac_report.pdf, 21 pages. It holds every run's table by group, the timeline and group bars, the coarse / full / blind sweeps (heatmaps, lines, parallel coordinates, per-cell tables), the speed-500 A/B, blind vs informed (table and heatmap), and retention.

## Blind sweep 2 with the fix (28 Sep 07:06–08:52 IST)

**Setup.** Blind (0 app_setting events); fast offset layer on; tol-scaled residual; tolerance estimate relaxes when hits vanish. Same start agent (sweep_full) and cell order as blind 1.

| | Blind 1 (last night) | Blind 2 (fix) |
|---|---|---|
| Mean eval error, 25 grid cells | 32.2 % | **16.6 %** |
| Median | 7.6 % | **4.0 %** |
| Cells ≤ 1 % | 6 | 7 |

**The 6 cells where the unknown size offset exceeds 2T:**

| Cell | Blind 1 | Blind 2 |
|---|---|---|
| 400/10 | 100 % | **2.6 %** |
| 400/100 | 99.8 % | **18.3 %** |
| 500/70 | 99.7 % | **20.6 %** |
| 500/100 | 100 % | **12.0 %** |
| 500/30 (2T 2.4 px) | 100 % | 100 % |
| 500/10 (2T 0.8 px) | 100 % | 100 % |

- **Other large gains:** 300/10 49.0 → 3.5 %; 300/100 43.4 → 6.7 %; 400/30 28.0 → 3.5 %.
- **The fast offset finds the unknown size offsets:** +11 px at size 70; +33 to +36 px at size 100 (needs +28); −20.7 px at size 10 (needs −22).
- **Regressions from offset carry-over:** 100/10 7.6 → 33.1 %; 500/50 36 → 82 %; 200/70 0.06 → 4.6 %. The offset learned in one cell is carried into the next. When the new cell needs a very different offset under a tight tolerance, there are no hits, and the ±30 px search sweep is too coarse for a 4 px tolerance.
- **Next:** on a detected change, shrink the carried offset toward 0 and scale the search sweep with the tolerance estimate.

## Outlier re-run (08:53–09:29 IST; informed, tol-scaled, from sweep_full's agent; 2 visits per cell)

| Cell (2T) | Full sweep eval | Visit 1 | Visit 2 | Verdict |
|---|---|---|---|---|
| 450/100 (13.6) | 18.76 % | 2.99 % | 0.37 % | Transient: the sweep value was an outlier |
| 400/60 (16.0) | 9.23 % | 0.40 % | 0.11 % | Transient |
| 250/20 (29.6) | 5.07 % | 0.39 % | 0.03 % | Transient |
| 450/90 (12.8) | 0.39 % | 3.09 % | 5.35 % | Spread 0.4–5 %: single 60 s windows at speed 450 vary by a few points |
| 450/10 (6.4) | 12.04 % | 10.60 % | 6.24 % | Consistently hard: the 6.4 px tolerance |

- **Conclusion:** the three large full-sweep outliers at moderate tolerances were one-window transients. 450/10 is genuinely harder.
- **Measurement:** single-window evals carry a few points of spread at speed 450. Repeats (as here) or longer eval windows are needed for fine comparisons.

**Speed-500 lead test (09:29–10:26 IST):** row500b_twopoint / row500b_poly2 / row500b_poly2_tau70 all started on the laptop (poly2 ended 10:07:08 rc=0; tau70 started 10:07:23). The analysis is pending: from 10:52 the laptop was unreachable from the Mac (SSH refused at 192.168.1.3; the Mac had moved to another network). Copy and analyse these runs once back on the home LAN.

**Speed-500 lead test results** (copied at 20:00 IST, back on the home network; each run starts from the sweep_full agent):

| Size (2T) | Eval: 2-pt / quad 45 / quad 70 | Train: 2-pt / quad 45 / quad 70 |
|---|---|---|
| 10 (0.8) | 90.6 / 89.2 / 93.5 | 95.8 / 93.8 / 89.9 |
| 20 (1.6) | 64.9 / 69.6 / **58.7** | 66.7 / 61.4 / **61.4** |
| 30 (2.4) | 46.3 / 49.2 / **28.8** | 48.6 / **24.3** / 31.9 |
| 40 (3.2) | 26.9 / 18.1 / **14.0** | 40.9 / 29.8 / **11.8** |
| 50 (4.0) | 18.3 / 30.4 / **4.3** | 21.6 / 10.6 / **9.6** |
| Mean, sizes 20–50 | 39.1 / 41.8 / **26.5** | 44.5 / 31.5 / **28.7** |

- **Quadratic lead with τ = 70 ms (the lag identified at speed 500) is best.**
- The quadratic lead with 45 ms helps training but not eval, so most of the gain is the correct lead amount.
- One run per variant; 60 s eval windows are noisy.
- **Next:** estimate τ online from the flags.

## Blind sweep 3: carry-over fix (28 Sep 20:05–21:52 IST)

**Setup.** Wide search plus lock-on added to blind 2's setup. Same start agent and cell order.

| | Blind 1 | Blind 2 | Blind 3 |
|---|---|---|---|
| Mean | 32.2 % | 16.6 % | 15.9 % |
| Median | 7.6 % | 4.0 % | 5.7 % |
| Cells ≤ 1 % | 6 | 7 | 8 |

- **Targeted cells fixed:** 100/10 33.1 → 12.0 %; 500/50 82.2 → 25.2 %.
- **Other gains:** 300/100 6.7 → 0.1 %; 400/100 18.3 → 5.0 %; 400/70 2.4 → 0.3 %.
- **New regressions:** 100/100 4.0 → 25.8 %; 200/10 5.6 → 21.3 %; 400/10 2.6 → 15.7 %; 500/70 20.7 → 41.1 %.
- **Reading:** lock-on commits to the first hits, whose mean can sit off-centre at wide tolerances, and single 60 s windows are noisy.
- **Next:** estimate the per-axis hit interval (centre and width) from all packets' flags over a sliding window, as sysid_lead.py does offline.

## Case study 100/10 started 21:51:59 IST (cs_100_10; 7 variants × 5 rounds × 60 s after a 3 min warm-up; ends ~22:31)

**Case study 100/10 result (21:52–22:31 IST; 5 rounds × 60 s deterministic eval per variant):**

| Variant | Error | Change vs base |
|---|---|---|
| base: two-point 45 ms | **0.64 %** | – |
| two-point 70 ms | 0.70 % | +0.06 ± 0.55 |
| quadratic 45 ms | 1.30 % | +0.66 ± 0.70 |
| quadratic 70 ms | 0.78 % | +0.14 ± 0.42 |
| two-point 45 ms + extrapolation | 0.40 % | −0.24 ± 0.52; better in 3/5 rounds |
| quadratic 70 ms + extrapolation | 0.91 % | – |
| echo | 7.75 % | – |

- **The baseline is already below 1 %** at the fastest, smallest setting when informed.
- **Extrapolation is best on average** (misses at green > 600 px/s: 6.1 → 2.6 %). The gain is within noise, and it costs responsiveness: packets/s 59 → 42 and displayed-command age 9 → 22 ms, because the command changes every 16 ms.
- **The quadratic lead (best at speed 500) is worse at the fastest pace.** The right lead is speed-dependent.

**Next:** case studies 150/10, 100/20 and 500/30. They test a gentler extrapolation resending every 24 ms (32 ms would exceed the app's 30 ms idle reset), plus τ 70 / 90 ms at speed 500.

**Case study 150/10 (22:38–23:12 IST):**

| Variant | Error | Change vs base | Packets/s | Command age |
|---|---|---|---|---|
| base: two-point 45 ms | 0.13 % | – | 59 | 9 ms |
| extrapolation, 16 ms resend | 0.09 % | −0.03 ± 0.15 | 43 | 22 ms |
| extrapolation, 24 ms resend | 0.13 % | – | 49 | 19 ms |
| two-point 70 ms | 0.18 % | – | – | – |
| quadratic 70 ms | 0.29 % | worse in 5/5 rounds | – | – |
| echo | 2.04 % | – | – | – |

- **All lead variants are well below 1 %.** The differences are within noise.
- **The gentle 24 ms extrapolation still backs up the app,** though less than the 16 ms one.

**Case study 100/20 (23:12–23:47 IST):**

| Variant | Error | Change vs base | Packets/s | Command age |
|---|---|---|---|---|
| base: two-point 45 ms | 0.97 % | – | – | – |
| extrapolation, 16 ms resend | 0.52 % | −0.44 ± 0.22; 5/5 rounds better | 42 | 24 ms |
| extrapolation, 24 ms resend | **0.47 %** | −0.50 ± 0.53; 4/5 | 48 | 19 ms |
| two-point 70 ms | 0.56 % | −0.41 ± 0.45; 4/5; no backlog | 59 | 9 ms |
| quadratic 70 ms | 0.95 % | – | – | – |
| echo | 5.91 % | – | – | – |

- **Here the longer lead or extrapolation halves the error.** The 70 ms two-point lead gets most of that gain without slowing the app.
- **Error above 600 px/s:** base 10.5 %; 70 ms lead 3.9 %; gentle extrapolation 3.3 %.

**Case study 500/30 (23:47–00:21 IST; 2T 2.4 px):**

| Variant | Error | Change vs base; rounds better |
|---|---|---|
| base: two-point 45 ms | 49.7 % | – |
| two-point 70 ms | 38.2 % | −11.8 ± 12.8; 4/5 |
| quadratic 70 ms | 33.7 % | −16.1 ± 10.4; 5/5 |
| quadratic 90 ms | 26.6 % | −23.4 ± 13.0; 5/5 |
| **quadratic 70 ms + extrapolation, 24 ms resend** | **19.8 %** | **−30.1 ± 18.3; 5/5** |
| echo | 78.8 % | – |

- **The winning variant costs little responsiveness here:** packets/s 57 (base 63), command age 17 ms. The slow green means small command changes.

## Worst-case studies: conclusion (28–29 Sep)

- **Fastest pace (speed 100–150), informed:** the two-point 45 ms lead already reaches 0.13–0.97 % (echo 2–8 %).
  - A 70 ms lead helps at 100/20 (0.97 → 0.56 %) and costs no responsiveness.
  - Extrapolation's small gains come with an app backlog (packets/s 59 → 42–49, command age 9 → 19–24 ms).
- **Slowest speed (500):** a longer, curvature-aware lead plus gentle extrapolation more than halves the error (49.7 → 19.8 % at size 30).
- **Next:**
  - a speed-scheduled lead as the informed default (fast: two-point 45–70 ms, no extrapolation; slow: quadratic 70–90 ms plus 24 ms extrapolation);
  - online estimation of τ from the flags (for blind speed changes);
  - the flag-based offset / tolerance estimator for blind mode.

## Per-speed lead and online flag fit (29 Sep)

**Built (commits e671620 and the one after):**
- `chase/online/flagfit.py`: online system identification from the hit flags.
  - Per axis and per candidate lag τ, it finds the interval [c−W, c+W] of `cmd − g − v·τ − off` that best separates hits from misses (Kadane over the sorted residuals).
  - The fit is accepted only with ≥30 hits and ≥15 misses on that axis in the last ~15 s, then EMA-smoothed.
  - The window is dropped when the fast offset layer loses the target.
- Speed-scheduled lead (`lead.schedule`), keyed on the app speed (informed) or the measured green pace (blind):

| App speed | Blind: pace | Lead |
|---|---|---|
| 100–150 | ≥150 px/s | two-point 45 ms + extrapolation, 24 ms resend |
| 200–450 | 53–150 | two-point 45 ms |
| 500 | <53 | quadratic 70 ms + extrapolation, 24 ms resend |

- Measured green pace per speed (blind sweep 3 medians): 100 → ~200 px/s, 200 → ~100, 300 → ~70, 400 → ~57, 500 → ~51.

**Run A: `sweep_coarse_sched` (07:49–09:35 IST).** Informed coarse sweep with the per-speed lead. The flag fit was logged only. Initialised from the full sweep's checkpoint.

| | Full sweep (coarse cells) | Coarse (old) | **Per-speed lead** |
|---|---|---|---|
| Mean eval error | 7.72 % | 12.25 % | **5.20 %** |
| Median | 0.34 % | 0.33 % | **0.25 %** |
| Cells ≤1 % | 17/25 | 17/25 | **19/25** |

Speed-500 cells:

| Size | Full sweep | Per-speed lead |
|---|---|---|
| 10 | 97.7 % | 91.9 % |
| 30 | 48.1 % | **23.1 %** |
| 50 | 21.1 % | **2.4 %** |
| 70 | 15.8 % | **1.5 %** |
| 100 | 0.8 % | **0.2 %** |

- Speed 100 stays at 0.2–0.4 %. 100/100 is 1.1 % (echo 6.2 %).
- **The one regression, 400/100 at 5.3 % (train 0.08 %), is a box-edge effect.**
  - During the eval the green went down to y ≈ 825, and the size-100 offset (+36 px) puts the target beyond the trust box's y limit of 790 px. 47 % of the y commands in the miss window sat at 790.
  - It is path luck in that one minute. It is not the lead.
- **Flag fit, logged only:**
  - The tolerance estimate is close at wide tolerances (200/50: 29–36 px vs 2T 37.6) and high at 500/50 (6–7 px vs 4.0).
  - The lag estimate is too noisy to use live (5–80 ms from fit to fit). Blind sweep 4 therefore applies the offset and tolerance only.

**Run B: `sweep_coarse_blind4` started 09:36 IST.** Blind coarse sweep with:
- the pace-scheduled lead;
- the flag fit applied to the offset (per accepted axis, not while lost) and the tolerance;
- the fast offset layer's wide search / lock-on for the lost state.

**Run B, blind sweep 4 (09:36–11:22 IST):** mean eval 8.79 %, 15/25 cells ≤1 % (blind 3: 15.9 %, 8/25).

## Day campaign 5, unattended (11:23–18:49 IST, all rc=0)

**Flag fit v2 (commit 6ccda0b):**
- An all-hit window raises W to the hits' spread (a lower bound).
- Blind estimates feed the policy's size/speed inputs (size from the total offset, speed ≈ 24000/pace) and the reward's 2T.

| Sweep | Mean eval | Median | ≤1 % |
|---|---|---|---|
| Blind 3 | 15.91 % | 5.66 | 8/25 |
| Blind 4 | 8.79 % | 0.61 | 15/25 |
| **Blind 5** | **6.96 %** | 0.82 | **17/25** |
| Blind 5, seed 13 | 8.04 % | 0.72 | 15/25 |
| Informed per-speed lead (A) | 5.20 % | 0.25 | 19/25 |
| Informed per-speed lead, seed 13 | 6.87 % | 0.19 | 17/25 |

- Blind now matches informed below speed 500. The worst blind-3 cells are fixed:
  - 100/10: 12.0 → 0.9 %;
  - 100/100: 25.8 → 0.1 %;
  - 200/10: 21.3 → 0.1 %;
  - 400/10: 15.7 → 0.4 %.

**Speed-500 blind diagnosis (b500_*; same 6 cells, each a blind jump from 200/50), eval error:**

| Cell | Blind, estimates fed | Blind, not fed | Informed |
|---|---|---|---|
| 500/30 | 26.2 % | 35.4 % | 23.7 % |
| 500/50 | **7.3 %** | 27.4 % | 4.7 % |
| 500/70 | **13.0 %** | 22.4 % | 3.6 % |

- Feeding the estimates closes most of the gap.

**Speed-500 lead push (cs_500_30b, cs_500_10b; reference q70cg):**
- 500/30:
  - q70cg 22.0 %;
  - q90cg 22.1 % (tie);
  - q90c (16 ms resend) 27.3 %;
  - tp90cg 32.7 %;
  - q110cg 33.7 %.
- 500/10: 90–94 % for every variant.
- The default stays.

**Flag-fit accuracy vs truth (informed runs, logging mode, eval rows):**
- offset: median |c| 0.7 px at speed 500, 2–5 px elsewhere;
- W/2T: median 0.46–0.79 at speeds 100–400 (a lower bound when the agent sits centred); 1.46 at speed 500;
- lag: median 20–40 ms, IQR 30–44 ms (unusable).

**Bottom edge.** The large errors at sizes 70–100 are mostly an out-of-box target (y > 790). Excluding those moments:
- 300/100 11.2 → 0 %;
- 500/100 6.5 → 0 %;
- 400/100 5.3 → 0.09 % and 10.9 → 0.46 %;
- 500/70 27.8 → 5.5 %.

**Box test (`ybox_test`, 19:50–19:58, y limit raised to 1000):**
- The app clamps the blue at y ≈ 804.
- Every time commands went beyond it, the app stopped applying commands (applied 0 %, packets/s 65 → 28–45).
  - It recovered twice after ~30 s.
  - It did not recover the third time (400/100 cell: 70 % eval, 100 % echo).
- A fresh connection at 200/50 (`health_check`, 20:00) was normal: 62–64 pk/s, 100 % applied, 98–100 % hits.
- **The 790 box is a guard. Beyond it the target is unreachable and the app's tracking breaks.**

**Next:**
- correct the flag fit's tolerance at speed 500 (1.5× too high: it sets the residual range and exploration cap);
- report the reachable-packet error for large sizes.

## Evening (29 Sep): blind speed 500, tolerance and lead choice

**Diagnosis:**
- **The tolerance estimate is inflated by the lead's prediction error.**
  - The fit sees the hit band in the agent's own coordinates (command − predicted green). Its half-width at speed 500 is ~2× the formula's 2T offline (500/50: 7–9 px vs 4.0; 500/30: 4.5–5 vs 2.4).
  - Using the displayed blue (from f8/f9) or a fixed lag changes little.
  - A noise-aware ML fit (box convolved with a Gaussian) does not recover 2T either.
- **The main cause of the blind speed-500 gap was the lead choice.** At speed 500 the pace EMA swings 41–59 px/s, overlapping speed 400. b500_feed ran the two-point lead in the 500/70 eval (13.0 % vs informed 3.6 %).

**Fix (a54ec66, 79e2805):**
- The speed-500 lead is picked by a latched tight regime: entered when a fit with misses gives W ≤ 8 px, left when W > 10 px.
- In the tight regime, the speed fed to the policy comes from inverting the 2T formula.
- The size is fed from the applied offset (fast layer), because the fit's c freezes in all-hit windows.
- Optional calibration `tol_calib_factor` (×0.67 for W < 10 px).

**Rerun of the b500 cells (20:23–21:31 IST).** Eval error %, then the mean of train + eval over the three speed-500 cells:

| Cell | Not fed | Fed (13:09) | **Lead by tolerance** | + calibration 0.67 | Informed | Informed repeat |
|---|---|---|---|---|---|---|
| 500/30 | 35.4 | 26.2 | 29.4 | 31.2 | 23.7 | 22.7 |
| 500/50 | 27.4 | 7.3 | 9.3 | 6.4 | 4.7 | 4.1 |
| 500/70 | 22.4 | 13.0 | **5.7** | 12.3 | 3.6 | 8.4 |
| train+eval mean | 26.3 | 20.3 | **13.8** | 17.7 | 10.7 | 12.2 |

- The lead choice closes most of the remaining gap.
- The calibration does not help, so it is dropped (factor 1.0).
- Single 60 s eval cells vary by ±4 points: the informed repeat at 500/70 gave 3.6 vs 8.4 %.
- Blind sweep 6 was restarted at 21:35 without the calibration. The first attempt is kept as `sweep_coarse_blind6_aborted`; the first b500_v3 attempt as `b500_v3_aborted`.

**Blind sweep 6 (21:35–23:22 IST): mean eval 19.3 % (8/25 ≤1 %), invalidated by an app backlog.**
- 21:53–22:21: 28–44 packets/s instead of ~60.
- 9 cells failed, mean 34.3 %: 300/100 84 %, 500/70 79 %, 400/50 59 %, 200/100 36 %.
- **Cause:** after the blind jump to 300/70, the fit read W = 5 px (true 28), because only the sliver where the old command overlaps the new band hit. That latched the speed-500 lead, whose extrapolated resend backed up the app at speed 300. The backlog kept the estimates wrong, and it only cleared at the 200/50 anchor.
- **Outside the backlog:** speeds 100–400 averaged 1.2 % (15 cells). 500/50 was 14.5 / 19.2 / 16.7 % (blind 5: 5.2 %), which is open.
- **Fix (135eda0):** strict tight entry (3 consecutive fits, pace < 62 px/s, not lost; exit above 72 px/s) and a backlog guard (extrapolation off below 38 pk/s, on above 52).
- **Blind sweep 7** with both fixes started 23:22 IST.

**Blind sweep 7 (29 Sep 23:22 – 30 Sep 01:08 IST): mean eval 6.91 %, the best blind mean.**
- **Backlog guard:** triggered about 10 times for 1–10 s each. Median 57 pk/s, lowest 30 s mean 43. No collapse.
- **Speeds 100–400, reachable packets:** 0.56 % (blind 5: 0.54 %).
- **Speed 500:** 500/50 5.7 %, 500/70 7.8 %, 500/100 0.5 %, 500/30 39 %.
- **13/25 cells ≤1 % (17 on reachable packets).** The 1–3 % cells are bottom edge (100/70, 400/70, 100/100) or within the 60 s eval scatter.

**Where things stand (reachable packets, 500/10 excluded):**

| | Mean | Speeds 100–400 |
|---|---|---|
| Informed | 1.21–1.51 % | 0.13 % |
| Blind 7 | 2.62 % | 0.56 % |
| Blind 3 | 11.82 % | 5.23 % |

Full table: `reports/latex/standing_table.tex`.

## Correction and repeat campaign status (30 Sep, 23:00 IST)

**The blind sweep 6 backlog was a power event.** The Windows System log (Kernel-Power, "Power source change") shows the laptop on battery from 21:52:45 to 22:20:29 on 29 Sep. That is exactly the backlog window (21:53–22:21).
- The tight-regime misfire at 300/70 was real.
- The throttled CPU on battery explains the whole-window collapse and its sudden end.
- The strict entry and backlog guard stay in as safeguards.

**Repeat campaign (campaign 8, from 10:06 IST):** 5 of 10 runs done by 23:00 (inf s21–s23, blind s21–s22), all rc=0.

**Two app stalls, both on battery:**

| On battery | Stall | Run | Cells affected |
|---|---|---|---|
| 15:33:50–15:46:23 | 15:33–15:47 | rep_inf_s22 | 400/30, 200/100, anchor 200/50 |
| 17:07:11–17:24:40 | 17:05–17:23 | rep_blind_s22 | 300/50, 400/70, 100/30, 300/10, 400/50 |

- During a stall: applied commands fell to 0–50 %, packets/s dropped, speed clicks did not take (pace stuck near speed 500), and even echo failed.
- `scripts/seed_summary.py` now flags cells with a metrics row below 50 % applied and reports a "clean" view without them.

**Partial results (clean view: reachable packets, stalled cells out, mean without 500/10):**

| | Mean | Speeds 100–400 | Speed 500, sizes 30–100 |
|---|---|---|---|
| Informed (3 seeds) | 1.49 ± 0.29 % | 0.15 ± 0.02 % | 8.0 ± 1.8 % |
| Blind (2 seeds) | 3.09 ± 0.47 % | 0.66 ± 0.20 % | 13.6 ± 0.5 % |

- Paired blind − informed: +1.76 ± 0.40 points.
