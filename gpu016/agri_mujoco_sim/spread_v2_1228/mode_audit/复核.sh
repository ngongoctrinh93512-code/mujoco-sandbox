#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/data/bamboo_mujoco_sim/.venv/bin/python
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -u mode_audit/compare.py > mode_audit/compare.log
"$PY" -u mode_audit/pairs.py > mode_audit/pairs.log
"$PY" -u mode_audit/verify.py
"$PY" -u mode_audit/game.py
sha256sum -c mode_audit/SHA256SUMS
