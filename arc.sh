#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
./venv310/bin/python -u arc_run.py 2>&1 | tee -a runs/arc/run.log
