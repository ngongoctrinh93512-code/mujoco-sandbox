#!/bin/bash
set -eu
cd /data/bamboo_mujoco_sim/v4
source ../.venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -u continuous/batch.py
