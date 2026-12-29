#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
R=${BASE:?}
GROUP=zhushan_pose6_dev
test -f cmdp_pose6/manifest.json
test -z "$(docker ps -q --filter label=cmdp_service=zhushan_cmdp_vision_1229)"
test -z "$(docker ps -q --filter label=cmdp_service=$GROUP)"
LD_LIBRARY_PATH=/usr/local/corex/lib /usr/local/corex/bin/ixsmi |grep -A1 -E ' (13|14|15) '
for g in 13 14 15;do bash "$BASE/scripts/guard_gpu_016.sh" "$g";done
python code/cmdp_pose_gpu6.py prepare
sha256sum code/cmdp_{pose_gpu6.py,pose_gpu6.sh,pose6.py,bmp6.py,camera_path6.py,spatial_server6.py,vision_server.py} cmdp_pose6/{manifest.json,input.npz,observation.npz} >cmdp_pose6/driver.sha256
pids=()
for g in 13 14 15;do
    if [[ -f cmdp_pose6/card$g.npz ]];then continue;fi
    name="${GROUP}_$g"
        docker run --rm --name "$name" --network none --pull=never --privileged --shm-size=6g \
          --cpus=5 --memory=64g --ulimit memlock=-1:-1 \
          --label owner=wam_race_1229 --label gpu="$g" --label cmdp_service="$GROUP" \
          -e CUDA_VISIBLE_DEVICES="$g" -e CMDP_PARTIAL=0 \
          -e CMDP_IDLE_SECONDS="${CMDP_IDLE_SECONDS:-300}" -e CMDP_GPU_BATCH="${CMDP_GPU_BATCH:-8}" -e CMDP_BATCH_MS="${CMDP_BATCH_MS:-3}" \
          -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e HOME=/tmp \
          -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 \
          -v "$R:/wam:ro" -v "$PWD/code:/work/code:ro" -v "$PWD/panorama:/work/panorama:ro" \
          -v "$PWD/cmdp_pose6:/work/cmdp_pose6:rw" \
          -w /work --entrypoint /bin/bash corex:4.4.0 -c \
          'export PYTHONPATH=/wam/src:/wam/assets/work/paper/out/compat:/wam/assets/work/paper/out/deps:/wam/assets/work/paper:"${PYTHONPATH:-}"; exec python3 -Bu code/cmdp_pose_gpu6.py "$1"' -- "$g" >"cmdp_pose6/card$g.log" 2>&1 &

    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1;done
for g in 13 14 15;do tail -3 "cmdp_pose6/card$g.log";done
exit "$failed"
