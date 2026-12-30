#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=${PY:-/data/bamboo_mujoco_sim/.venv/bin/python}
g++ -std=c++17 -O3 solver.cpp -o disc
g++ -std=c++17 -O3 auger.cpp -o auger
"$PY" -u auger.py
"$PY" -u batch.py force
"$PY" -u batch.py extra force
"$PY" -u batch.py contrast force
bash ../sim/build.sh
"$PY" -u response.py
