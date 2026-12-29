#!/usr/bin/env bash
# If client supervision disappears while the two local jobs run, the server
# can finish the same four-site trial once. Requires their exact process IDs.
set -euo pipefail
: "${BASE:?}"
d=cmdp_race7
[[ "$#" == 2 && "$1" =~ ^[0-9]+$ && "$2" =~ ^[0-9]+$ ]]
export PYTHONPATH=.:${PYTHONPATH:-}
date
for task in "$1" "$2"; do
    tail --pid="$task" -s 30 -f /dev/null
done
date
[[ ! -e "$d/vision_claim.txt" && ! -e "$d/gpu.log" ]] || exit 0
python -Bu code/cmdp_ready7.py >"$d/server_precheck.log" 2>&1
bash code/cmdp_gpu7.sh >"$d/gpu.log" 2>&1
for g in 13 14 15;do bash "$BASE/scripts/guard_gpu_016.sh" "$g";done
python -Bu code/cmdp_check7.py
python -Bu code/cmdp_effect7.py
date
