#!/usr/bin/env bash
set -euo pipefail
R=${BASE:-/data/wam_v26_gpu016}
G=${CARD:-0}
case "$G" in 0|1|2|3|4|5|6|7|8|9|12|13|14|15) ;; *) exit 97;; esac
bash "$R/scripts/guard_gpu_016.sh" "$G"
docker run --rm --network none --pull=never --privileged --shm-size=6g \
  --cpus=5 --memory=64g --ulimit memlock=-1:-1 \
  --label owner=wam_race_1229 --label gpu="$G" -e CUDA_VISIBLE_DEVICES="$G" \
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$R:/wam:ro" -v "$PWD/code:/work/code:ro" -v "$PWD/render:/work/render:ro" -v "$PWD/panorama:/work/panorama:ro" -v "$PWD/encoder:/work/encoder:rw" \
  -w /work --entrypoint /bin/bash corex:4.4.0 -c 'export PYTHONPATH=/wam/src:/wam/assets/work/paper/out/compat:/wam/assets/work/paper/out/deps:/wam/assets/work/paper:"${PYTHONPATH:-}"; exec python3 -Bu "$@"' -- "$@"
