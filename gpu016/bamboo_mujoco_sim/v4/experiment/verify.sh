set -eu
source ../.venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiment.score
python -m experiment.benchmark
python -m experiment.report
test -e experiment/smoke_01/telemetry.npz || python -m experiment.scenario experiment/example.json experiment/smoke_01
python -m experiment.verify
../v3/web/browser/bin/python experiment/qa.py
