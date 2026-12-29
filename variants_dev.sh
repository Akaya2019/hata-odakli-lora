#!/bin/bash
set -eu
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MPLCONFIGDIR="$PWD/runs/mpl"
for method in E6 E7 E8; do
  ./venv310/bin/python variants_dev.py "$method"
done
