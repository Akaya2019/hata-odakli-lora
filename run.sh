#!/bin/bash
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 MPLCONFIGDIR="$PWD/runs/mpl" OMP_NUM_THREADS=4
exec ./venv310/bin/python experiment.py "$@"
