# Overnight log (2026-09-24)
- 02:32 — All three WF-3a agents were killed by the session rate limit (~22:58, reset 02:30). Partial work on disk: ENV-2 (chase_env.py, controllers.py, eval_policy.py, tests/envs/test_clock.py, test_controller.py), CL-B (delay.py, filters.py, registry.py, eval_grid.py). CL-A produced no files. Relaunching all three with "resume from disk" instructions.
- 02:42 — ENV-2 done & committed (command clock, controller mode). Oracle (500,10) ideal 1.07 %, nominal 4.88 % on 5.5 ms clock. CL-A / CL-B running.
