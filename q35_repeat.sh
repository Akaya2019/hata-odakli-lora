#!/bin/bash
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MPLCONFIGDIR="$PWD/runs/mpl"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py=./venv310/bin/python
for model in q35 q359; do
    "$py" -u q35_train.py "$model" --mode e2
done
for seed in 52 62; do
    for model in q35 q359; do
        "$py" -u q35_train.py "$model" --seed "$seed"
    done
    "$py" q35_report.py --seed "$seed"
done
