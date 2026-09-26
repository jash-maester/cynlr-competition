#!/bin/sh
# Autoresearch wave 3 (extra seeds): evaluate once training exits; same profiles/cells/seeds as waves 1-2 (paired).
cd /Users/jash/Work/CynLR
while [ "$(ps aux | grep train_sac | grep -v grep | wc -l)" -gt 0 ]; do sleep 30; done
A2=$(ls -d runs/blend_jpf_sa_dr2_pmix_smix_seed2_*); R1=$(ls -d runs/residual_jpf_sa_dr2_pmix_smix_seed1_*)
R2=$(ls -d runs/residual_jpf_sa_dr2_pmix_smix_seed2_*); P1=$(ls -d runs/pure_dr2_pmix_smix_seed1_*)
B3=$(ls -d runs/blend_jpf_dr2_pmix_smix_seed3_*)
exec uv run python scripts/evaluate.py --methods jpf sac:$A2 sac:$R1,$R2 sac:$P1 sac:$B3 \
  --no-base --baseline jpf --profiles s_nominal s_relaxed s_heavy s_extreme f_rxslow realistic \
  --cells 200,50 300,25 100,10 --paths 64 --workers 6 --out-dir reports/results/autoresearch --tag wave3
