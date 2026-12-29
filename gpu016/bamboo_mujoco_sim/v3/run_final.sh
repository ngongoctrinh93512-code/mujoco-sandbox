set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source ../.venv/bin/activate
python confirm.py
cd final
sha256sum ../validation_jobs.csv ../confirm_ids.csv src/*/*.py contracts/schema.py validate.py simulate.py > freeze.sha256
python validate.py
