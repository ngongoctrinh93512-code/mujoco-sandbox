#!/usr/bin/env bash
# Isolated single-accelerator runtime. Only paper/out gets server write access.
set -euo pipefail
cd "$(dirname "$0")/.."
dev=${DEVICE:-6}
[[ "$dev" =~ ^[0-9]+$ ]] && [[ -c "/dev/iluvatar$dev" ]] || { echo 'unknown GPU'; exit 2; }
mkdir -p paper/out
exec docker run --rm --pull=never --network none --cap-drop=ALL --security-opt=no-new-privileges \
  --device="/dev/iluvatar$dev" --shm-size=2g --cpus=10 --memory=64g \
  -e "HOST_GPU=$dev" -e HF_HUB_OFFLINE=1 -e WANDB_MODE=disabled -e TRANSFORMERS_OFFLINE=1 \
  -e HF_HOME=/tmp/hf -e TOKENIZERS_PARALLELISM=false -e PYTHONDONTWRITEBYTECODE=1 \
  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 \
  -v "$PWD":/work:ro -v "$PWD/paper/out":/out:rw -w /work/paper \
  --entrypoint /bin/bash corex:4.3.0 -lc 'export PYTHONPATH=/out/compat:/out/deps:/work/paper:/work/gpu:/work:"$PYTHONPATH";export PATH="/out/deps/bin:$PATH";exec "$@"' -- "$@"
