#!/bin/bash
set -eu
cd /data/bamboo_mujoco_sim/v4/logstudy/v43
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec ../../../.venv/bin/python -Bu bamboo_qc.py >> bamboo_qc.log 2>&1
