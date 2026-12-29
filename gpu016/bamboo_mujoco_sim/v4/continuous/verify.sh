#!/bin/bash
set -eu
cd /data/bamboo_mujoco_sim/v4
source ../.venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python continuous/checks.py
python continuous/eval.py
python continuous/offset.py
python continuous/build_replay.py
python continuous/report.py
../v3/web/browser/bin/python continuous/qa.py
sha256sum src/physics/propulsion_battery.py src/control/mission_fsm.py src/run_sim.py src/terrain/elevation.py contracts/spec.yaml contracts/schema.py continuous/{*.py,*.sh,*.tpl,tasks.csv,missions.csv,phases.csv,trips.csv,summary.json,offset*,replay.html} | sort -u > continuous/hash.sha256
