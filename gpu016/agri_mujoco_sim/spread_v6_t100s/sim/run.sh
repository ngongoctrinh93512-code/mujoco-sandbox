#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PY=${PY:-/data/bamboo_mujoco_sim/.venv/bin/python}
export N_WORKERS=${N_WORKERS:-10}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=$PWD/.mpl
export PYTHONDONTWRITEBYTECODE=1
unset V6_PREVIEW
bash build.sh
"$PY" -Bu control.py
"$PY" -Bu diagnostics.py
"$PY" -Bu tracking.py
"$PY" -Bu replay.py
"$PY" -Bu figures.py
"$PY" -Bu verify.py
if [[ -e ../dem/results/0_1_0_full.csv ]]; then
  "$PY" -Bu full_check.py
  "$PY" -Bu full_policy.py
fi
