#!/bin/sh
# Autoresearch P3: evaluate wave 1 on the key robustness profiles once all training runs have exited.
cd /Users/jash/Work/CynLR
while [ "$(ps aux | grep train_sac | grep -v grep | wc -l)" -gt 0 ]; do sleep 30; done
R0=$(ls -d runs/residual_jpf_dr_pmix_smix_seed0_*); R1=$(ls -d runs/residual_jpf_dr_pmix_smix_seed1_*)
B0=$(ls -d runs/blend_jpf_dr_pmix_smix_seed0_*); B1=$(ls -d runs/blend_jpf_dr_pmix_smix_seed1_*)
P0=$(ls -d runs/pure_dr_pmix_smix_seed0_*)
exec uv run python scripts/evaluate.py --methods lead jpf jpf_sa env:jpf oracle sac:$R0,$R1 sac:$B0,$B1 sac:$P0 \
  --no-base --baseline jpf --profiles s_nominal s_relaxed s_heavy s_extreme f_rxslow realistic harsh \
  --cells 200,50 300,25 100,10 --paths 64 --workers 6 --out-dir reports/results/autoresearch --tag wave1
