#!/bin/bash
# Clean self-contained Multi-GPU CoreX 4.4.0 DDP runner for /data/wam_v26_gpu016.
# Strictly runs guard_gpu_016.sh on EVERY requested GPU ({0..10, 12..15} ONLY; GPU 11 FORBIDDEN!).
set -euo pipefail
R=/data/wam_v26_gpu016
CARDS="${CARDS:-0,1,2,3}"
CPUS="${CPUS:-32}"
MEM="${MEM:-256g}"
MASTER_PORT="${MASTER_PORT:-29616}"

IFS=',' read -ra ARR <<< "$CARDS"
NPROC="${#ARR[@]}"
for g in "${ARR[@]}"; do
  bash "$R/scripts/guard_gpu_016.sh" "$g"
done

NAME_ARGS=""
if [[ -n "${CNAME:-}" ]]; then
  docker rm -f "$CNAME" >/dev/null 2>&1 || true
  NAME_ARGS="--name $CNAME --label owner=swapwam_v26_gpu016 --label gpu=$CARDS"
fi

docker run --rm ${NAME_ARGS} --privileged \
  -e CUDA_VISIBLE_DEVICES="${CARDS}" \
  -v "$R:/wam:rw" \
  -v /data/openwam_A0048_v26_1080p10hz:/v26vid:ro \
  --pull=never --network none --tmpfs /tmp:size=16g --shm-size=32g \
  -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp \
  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=1 \
  -e NCCL_IB_DISABLE=1 -e NCCL_DEBUG=WARN -e NCCL_SOCKET_IFNAME=lo -e GLOO_SOCKET_IFNAME=lo \
  -e MASTER_ADDR=127.0.0.1 -e MASTER_PORT="$MASTER_PORT" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e WANDB_MODE=disabled -e HF_HOME=/tmp/hf \
  --cpus="$CPUS" --memory="$MEM" -w /wam \
  --entrypoint /bin/bash corex:4.4.0 -c \
  'export PYTHONPATH=/wam/src:/wam/assets/work/paper/out/compat:/wam/assets/work/paper/out/deps:/wam/assets/work/paper:"${PYTHONPATH:-}"; exec torchrun --nnodes=1 --nproc_per_node='"$NPROC"' --master_addr=127.0.0.1 --master_port='"$MASTER_PORT"' "$@"' -- "$@"
