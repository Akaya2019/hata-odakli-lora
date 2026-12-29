#!/bin/bash
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MPLCONFIGDIR="$PWD/runs/mpl"
exec ./venv310/bin/python -u e9_train.py "$@"
