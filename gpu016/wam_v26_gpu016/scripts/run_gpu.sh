#!/bin/bash
# Clean self-contained CoreX 4.4.0 GPU runner for /data/wam_v26_gpu016 (ZERO /e6../e64 mounts!).
# Strictly enforces guard_gpu_016.sh ({0..10, 12..15} ONLY; GPU 11 FORBIDDEN!).
set -euo pipefail
R=/data/wam_v26_gpu016
G="${CARD:-0}"
CPUS="${CPUS:-6}"
MEM="${MEM:-96g}"

bash "$R/scripts/guard_gpu_016.sh" "$G"

if [[ "$G" != "cpu" ]]; then
  GPU_ARGS="--privileged -e CUDA_VISIBLE_DEVICES=${G}"
else
  GPU_ARGS="-e CUDA_VISIBLE_DEVICES="
fi

NAME_ARGS=""
if [[ -n "${CNAME:-}" ]]; then
  docker rm -f "$CNAME" >/dev/null 2>&1 || true
  NAME_ARGS="--name $CNAME --label owner=swapwam_v26_gpu016 --label gpu=$G"
fi

docker run --rm ${NAME_ARGS} ${GPU_ARGS} \
  -v "$R:/wam:rw" \
  -v /data/openwam_A0048_v26_1080p10hz:/v26vid:ro \
  --pull=never --network none --tmpfs /tmp:size=8g --shm-size=8g \
  -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e WANDB_MODE=disabled -e HF_HOME=/tmp/hf \
  --cpus="$CPUS" --memory="$MEM" -w /wam \
  --entrypoint /bin/bash corex:4.4.0 -c \
  'export PYTHONPATH=/wam/src:/wam/assets/work/paper/out/compat:/wam/assets/work/paper/out/deps:/wam/assets/work/paper:"${PYTHONPATH:-}"; exec python3 -Bu "$@"' -- "$@"
