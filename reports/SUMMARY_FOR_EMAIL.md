Chase the Dot — submission summary

I treated the task as system identification followed by control. Only a Windows build was available and I had no Windows machine, so I recovered the app's behaviour from the shipped binary (a LabVIEW app built with debugging enabled, so its block diagram is readable). From that I wrote a behavioural spec with confidence tags and an independent review, and built a continuous-time digital twin of the app's three unsynchronised loops, a TCP stub server and a Gymnasium-style environment.

Findings that shape the problem:
- The green position in each packet is 36–72 ms stale, while the error flags are fresh.
- Bytes 8–15 are |green − blue|, not the blue position.
- Scoring happens on every 5 ms UI tick and resets for each path.
- The tolerance shrinks with speed, from ±45.6 px (speed 100) to ±0.8 px (speed 500, size 10).
- Most misses happen just after a new path starts, because the client sees it late.

Results (twin, 96 held-out paths per cell, mean Error %):
- jpf, a particle filter over the recovered path-generation rule (classical, deployable): 0.85 % at speed 200 / size 50 (66 % of paths under 1 %) and 0.70 % at speed 300 / size 25, against 1.74 % and 1.42 % for a tuned velocity-lead controller. It is the first method below the 1 % target on average.
- Residual SAC on top of jpf (pure PyTorch): best at speed 300 / size 25 (0.63 %) and speed 100 / size 10 (6.4 % vs 9.6 %); it does not yet generalise to harsh, stall-heavy timing, where jpf stays the robust choice.
- Oracle: 0 % in normal timing, which validates the twin's timing and credit chain.

Nothing is validated on the real app yet. A one-hour Windows runbook (sysid, profile fit, live evaluation of jpf and SAC) is ready.

Report: reports/REPORT.md · Code: chase/ · 262 tests.
