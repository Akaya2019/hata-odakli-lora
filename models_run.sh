#!/bin/bash
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MPLCONFIGDIR="$PWD/runs/mpl"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
py=./venv310/bin/python
for model in q4 m7; do
    "$py" -u models_probe.py "$model" --micro 16
done
for seeds in 42 "52 62"; do
    "$py" -u models_train.py --stages core --seeds $seeds
done
"$py" models_report.py core
for stage in variants cross rank expanded; do
    "$py" -u models_train.py --stages "$stage"
    "$py" models_report.py "$stage"
done
