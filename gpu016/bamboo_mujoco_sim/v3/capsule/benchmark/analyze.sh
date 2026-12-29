set -eu
source ../.venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python evaluate.py > evaluate.log 2>&1
python figures.py
