#!/usr/bin/env bash
# From the project root on gpu016: bash code/cmdp_vision.sh start|status|stop
# Optional CMDP_CARDS="13 14 15", CMDP_PARTIAL=1 for an explicit smoke test only.
set -euo pipefail
cd "$(dirname "$0")/.."
R=${BASE:-/data/wam_v26_gpu016}
PY=/data/bamboo_mujoco_sim/.venv/bin/python
GROUP=zhushan_cmdp_vision_1229
read -ra cards <<< "${CMDP_CARDS:-13 14 15}"
[[ "${#cards[@]}" -ge 1 ]]
for g in "${cards[@]}"; do
    case "$g" in 13|14|15) ;; *) echo "Invalid worker GPU" >&2;exit 97 ;; esac
done
case "${1:-}" in
status)
    CMDP_CARDS="${cards[*]}" "$PY" -Bu code/cmdp_vision.py
    ;;
stop)
    for g in "${cards[@]}";do
        name="${GROUP}_$g"
        cid=$(docker ps -q --no-trunc --filter "name=^/${name}$" --filter "label=cmdp_service=$GROUP" --filter "label=gpu=$g")
        if [[ -n "$cid" ]];then
            [[ "$cid" =~ ^[a-f0-9]{64}$ ]]
            docker stop --timeout 8 "$cid"
        fi
    done
    ;;
start)
    partial=${CMDP_PARTIAL:-0}
    [[ "$partial" =~ ^[01]$ ]]
    CMDP_PARTIAL="$partial" PYTHONPATH=code "$PY" -Bu - <<'PY'
from cmdp_vision_server import clips
files,h,n=clips()
print('validated clips',len(files),'missing',n,h,flush=True)
PY
    mkdir -p encoder/cmdp_vision
    for g in "${cards[@]}"; do
        bash "$R/scripts/guard_gpu_016.sh" "$g"
        name="${GROUP}_$g"
        docker run -d --rm --name "$name" --network none --pull=never --privileged --shm-size=6g \
          --cpus=5 --memory=64g --ulimit memlock=-1:-1 \
          --label owner=wam_race_1229 --label gpu="$g" --label cmdp_service="$GROUP" \
          -e CUDA_VISIBLE_DEVICES="$g" -e CMDP_PARTIAL="$partial" \
          -e CMDP_IDLE_SECONDS="${CMDP_IDLE_SECONDS:-300}" -e CMDP_GPU_BATCH="${CMDP_GPU_BATCH:-8}" -e CMDP_BATCH_MS="${CMDP_BATCH_MS:-3}" \
          -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp \
          -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 \
          -v "$R:/wam:ro" -v "$PWD/code:/work/code:ro" -v "$PWD/panorama:/work/panorama:ro" \
          -v "$PWD/encoder/cmdp_vision:/work/encoder/cmdp_vision:rw" \
          -w /work --entrypoint /bin/bash corex:4.4.0 -c \
          'export PYTHONPATH=/wam/src:/wam/assets/work/paper/out/compat:/wam/assets/work/paper/out/deps:/wam/assets/work/paper:"${PYTHONPATH:-}"; exec python3 -Bu code/cmdp_spatial_server6.py "$1" >> "encoder/cmdp_vision/worker$1.log" 2>&1' -- "$g"
        echo "Requested $name; check encoder/cmdp_vision/worker$g.log and status."
    done
    ;;
*) echo 'Usage: bash code/cmdp_vision.sh start|status|stop' >&2;exit 2;;
esac
