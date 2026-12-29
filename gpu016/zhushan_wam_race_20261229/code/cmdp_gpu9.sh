#!/usr/bin/env bash
# Offline feature extraction only. No contestants, no 20-site run.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.:${PYTHONPATH:-}
export PYTHONUNBUFFERED=1 CMDP_CARDS='13 14 15' CMDP_IDLE_SECONDS=500 CMDP_CHUNK=8 CMDP_GPU_BATCH=8
d=cmdp_stack9
date
python -Bu code/cmdp_stream9.py after
[[ -z "$(docker ps -q --filter label=cmdp_service=zhushan_cmdp_vision_1229)" ]] || exit 22
[[ ! -f "$d/command_features.npz" && ! -f "$d/motion_features.npz" ]] || exit 23
LD_LIBRARY_PATH=/usr/local/corex/lib /usr/local/corex/bin/ixsmi |grep -A1 -E ' (13|14|15) '
for c in 13 14 15;do bash "$BASE/scripts/guard_gpu_016.sh" "$c";done
sha256sum -c "$d/stream.sha256"
sha256sum -c cmdp_joint4/lock.sha256
trap 'bash code/cmdp_vision.sh stop' EXIT
bash code/cmdp_vision.sh start
timeout 2700 python -Bu code/cmdp_stream9.py stream
python -Bu code/cmdp_vision.py > "$d/service.json"
date
