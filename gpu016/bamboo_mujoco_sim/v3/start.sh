set -eu
source ../.venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python prepare.py
sha256sum jobs.csv truth.csv simulate.py prepare.py src/*/*.py > lock.sha256
python simulate.py
