#!/bin/zsh
# Continuous DDPM training with auto-restart on crash.
#
# Runs `diffusion.py train` to a wall-clock budget. If the process dies for any
# reason (crash, OOM, transient MPS error) it restarts and resumes from
# checkpoints/ddpm_mnist_latest.pt — so the run is effectively continuous and
# survives the overnight window unattended. Exits cleanly once training reaches
# its step/hour budget (exit 0).
#
# Usage:  ./run_diffusion_training.sh            # ~26h budget, default config
#         MAX_HOURS=12 ./run_diffusion_training.sh
#
# Stop it:  pkill -f "diffusion.py train"   (then also kill this wrapper if needed)

cd "${0:A:h}"   # the python/ dir
PY=/Library/Developer/CommandLineTools/usr/bin/python3

MAX_STEPS=${MAX_STEPS:-400000}     # high cap; wall budget below is the real bound
MAX_HOURS=${MAX_HOURS:-26}         # ~past the 24h window; auto-stops if untouched
BASE=${BASE:-64}

attempt=0
while true; do
    attempt=$((attempt + 1))
    echo "[wrapper] attempt $attempt starting $(date '+%Y-%m-%d %H:%M:%S')"
    $PY diffusion.py train \
        --max-steps "$MAX_STEPS" --max-hours "$MAX_HOURS" \
        --base "$BASE" --T 1000 --batch-size 128 --lr 2e-4 --ema-decay 0.9999 \
        --max-rot-deg 10 --max-trans-px 2 \
        --val-every 500 --sample-every 2000 --latest-every 2000 \
        --ckpt-every 20000 --auto-resume \
        --ckpt checkpoints/ddpm_mnist.pt
    code=$?
    if [ $code -eq 0 ]; then
        echo "[wrapper] training reached its budget (exit 0) $(date '+%Y-%m-%d %H:%M:%S')"
        break
    fi
    echo "[wrapper] exited $code — resuming from _latest.pt in 20s $(date '+%Y-%m-%d %H:%M:%S')"
    sleep 20
done
