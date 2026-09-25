#!/bin/sh
# Autoresearch P5: evaluate wave 2 (same profiles/cells/seeds as wave 1 → paired with wave1.json) once training exits.
cd /Users/jash/Work/CynLR
while [ "$(ps aux | grep train_sac | grep -v grep | wc -l)" -gt 0 ]; do sleep 30; done
A0=$(ls -d runs/blend_jpf_sa_dr2_pmix_smix_seed0_*); A1=$(ls -d runs/blend_jpf_sa_dr2_pmix_smix_seed1_*)
R0=$(ls -d runs/residual_jpf_sa_dr2_pmix_smix_seed0_*); P0=$(ls -d runs/pure_dr2_pmix_smix_seed0_*)
B2=$(ls -d runs/blend_jpf_dr2_pmix_smix_seed2_*)
exec uv run python scripts/evaluate.py --methods lead jpf jpf_sa oracle sac:$A0,$A1 sac:$R0 sac:$P0 sac:$B2 \
  --no-base --baseline jpf --profiles s_nominal s_relaxed s_heavy s_extreme f_rxslow realistic \
  --cells 200,50 300,25 100,10 --paths 64 --workers 6 --out-dir reports/results/autoresearch --tag wave2
