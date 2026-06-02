#!/bin/zsh
# Staged DPS hyperparameter sweep program (~2-3h). Each stage writes its own
# timestamped dir under outputs/sweeps/ with summary.csv + heatmap/lineplot.
cd "${0:A:h}"
PY=/Library/Developer/CommandLineTools/usr/bin/python3
W=${W:-8}

echo "===== STAGE 1: zeta x eta (clean, N=20) =====  $(date '+%H:%M:%S')"
$PY dps_sweep.py --axis1 zeta 30 100 200 300 --axis2 eta 0 0.5 1.0 \
    --per-class 2 --n-steps 300 --n-samples 10 --n-workers $W --label s1_zeta_eta

echo "===== STAGE 2: n_samples curve (clean, N=50) =====  $(date '+%H:%M:%S')"
$PY dps_sweep.py --axis1 n_samples 1 5 10 20 40 \
    --per-class 5 --n-steps 300 --zeta 100 --eta 1.0 --n-workers $W --label s2_nsamples

echo "===== STAGE 3: noise robustness (N=30, B=20) =====  $(date '+%H:%M:%S')"
$PY dps_sweep.py --axis1 noise_std 0 0.01 0.03 0.1 \
    --per-class 3 --n-steps 300 --zeta 100 --eta 1.0 --n-samples 20 \
    --n-workers $W --label s3_noise

echo "===== ALL SWEEPS DONE =====  $(date '+%H:%M:%S')"
