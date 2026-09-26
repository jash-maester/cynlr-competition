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
