Chase the Dot — submission summary

I treated the task as system identification followed by control. Only a Windows build was available and I had no Windows machine. So I recovered the app's behaviour from the shipped binary: it is a LabVIEW app built with debugging enabled, so its block diagram is readable. From that I wrote a behavioural spec with confidence tags and an independent review. On top of the spec I built a continuous-time digital twin of the app's three unsynchronised loops, a TCP stub server and a Gymnasium-style environment.

Findings that shape the problem:
- The green position in each packet is 36–72 ms stale, while the error flags are fresh.
- Bytes 8–15 are |green − blue|, not the blue position.
- Scoring happens on every 5 ms UI tick and resets for each path.
- The tolerance shrinks with speed, from ±45.6 px (speed 100) to ±0.8 px (speed 500, size 10).
- The perfect command is Pb = Pg + Sg − 20, not centre alignment.

Results (twin, nominal timing, 96 held-out paths, speed 200 / size 50, mean Error %):
- Best classical client (finite-difference lead with delay estimation and a 5.5 ms command clock): 1.74 %.
- Residual SAC (pure PyTorch, 3 seeds): 1.47 ± 0.06 %.
- Pure SAC (1 seed): 1.28 %.
- Oracle: 0 %.
Harsh-timing and speed-100 residual results: [NOT FINAL — pending reports/results/wf4b.md].

Misses concentrate in the ~120 ms after path junctions, where every causal predictor is blind. At speed 100 this makes < 1 % unreachable from the packet green alone, so the next step is active sensing with the fresh flags.

Nothing is validated on the real app yet. A one-hour Windows runbook (sysid, profile fit, live evaluation) is ready.

Report: reports/REPORT.md · Code: chase/ · 215 tests.
