set -eu
source ../.venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python historical.py
cd final
python prior_run.py
