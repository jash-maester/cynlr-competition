"""Online SAC against the live app: actor (real-time loop) + learner (SAC updates) + supervisor.

Modules: state (observation), limiter (trust region), verify (command application), reward, transitions
(n-step assembly + shards), policy (numpy actor + weights files), schedule (modes), common (config, atomic IO),
actor / learner (process entry points). The supervisor is scripts/online_run.py.
"""
