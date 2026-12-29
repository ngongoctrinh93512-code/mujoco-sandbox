#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 CMDP_CARDS='13 14 15' CMDP_IDLE_SECONDS=180
mkdir -p cmdp_two4
[[ -z "$(docker ps -q --filter label=cmdp_service=zhushan_cmdp_vision_1229)" ]] || exit 22
for c in 13 14 15; do bash "$BASE/scripts/guard_gpu_016.sh" "$c";done
trap 'bash code/cmdp_vision.sh stop' EXIT
bash code/cmdp_vision.sh start
timeout 980 python -u code/cmdp_two4.py gpu
if [[ "${CMDP_PROBE4:-0}" == 1 ]]; then
    timeout 120 python -u code/cmdp_probe4.py query
fi
python code/cmdp_vision.py > cmdp_two4/service_end.json
