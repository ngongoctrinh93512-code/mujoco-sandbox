#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 CMDP_CARDS='13 14 15' CMDP_IDLE_SECONDS=180 CMDP_CHUNK=8 CMDP_GPU_BATCH=8
case "$1" in
    video) d=cmdp_video5; driver=code/cmdp_video5.py;;
    race) d=cmdp_race5; driver=code/cmdp_race5.py;;
    *) exit 20;;
esac
mkdir -p "$d"
[[ -z "$(docker ps -q --filter label=cmdp_service=zhushan_cmdp_vision_1229)" ]] || exit 22
LD_LIBRARY_PATH=/usr/local/corex/lib /usr/local/corex/bin/ixsmi |grep -A1 -E ' (13|14|15) '
for c in 13 14 15;do bash "$BASE/scripts/guard_gpu_016.sh" "$c";done
sha256sum -c cmdp_joint4/lock.sha256
sha256sum code/cmdp_gpu5.sh "$driver" >"$d/driver.sha256"
trap 'bash code/cmdp_vision.sh stop' EXIT
bash code/cmdp_vision.sh start
timeout 1600 python -u "$driver" gpu
python code/cmdp_vision.py >"$d/service.json"
