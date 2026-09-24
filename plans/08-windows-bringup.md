# 08 — Windows Bring-up (P6, once hardware is available)

## Setup
1. Install via `Install.exe` **as administrator** (needed for Load/Save).
2. If the app hangs at launch: set `DebugServerWaitOnLaunch=False` in `Cy_RL_PS.ini`.
3. Allow inbound TCP 6102 in Windows Firewall if the agent runs on the Mac and talks over the LAN.
   - Preferred for final numbers: run the agent **on the same Windows machine** (localhost) to cut network jitter.
     The client code is pure Python/PyTorch, so it's portable.

## Measuring the real system (`scripts/sysid.py`), about 30 min
| Experiment | Measures | Compared with |
|---|---|---|
| Passive log, no commands, 5 min | T₂, T₄, jitter, duplicate/skip rate, path shapes, junction behaviour, seed distribution | SPEC + simulator |
| Step test (fixed → jump) | Command→effect delay distribution, clipping | timing.py |
| Tolerance sweep (offsets at each size) | Ball_Bounds(size), box shape, edge strictness | bounds.py |
| Rate test (0.5× / 1× / 2× sends) | L3 queue backlog behaviour | timing.py |
| C-mode edge cases | Range rejection, mid-path reset | protocol.py |

## Checking the simulator
- Fit the simulator's timing parameters to the measured distributions → a new `windows` profile.
- Pass criterion: every classical baseline's Error % in the simulator (windows profile) is within ±0.3 pp of the real app.

## Final runs
1. Evaluate all methods live (Testing Mode), headline + reduced grid, 50 paths per cell.
2. Optional: fine-tune A2/A3 online on the real app (SAC is off-policy, so replay from the real logs helps) for ~30 min.
3. Report the simulator vs real table.
