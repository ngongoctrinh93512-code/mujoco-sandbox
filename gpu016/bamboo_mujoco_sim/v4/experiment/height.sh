set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u -m experiment.batch bare 20 >experiment/bare.log 2>&1
