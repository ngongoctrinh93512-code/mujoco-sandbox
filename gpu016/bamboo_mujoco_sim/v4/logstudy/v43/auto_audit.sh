#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /data/bamboo_mujoco_sim/v4/logstudy/v43
while systemctl is-active --quiet zh43-physics; do
  ../../../.venv/bin/python audit.py --dyn-only
  sleep 90
done
../../../.venv/bin/python audit.py --dyn-only
