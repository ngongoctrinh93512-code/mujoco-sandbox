#!/usr/bin/env bash
set -euo pipefail
pids=()
card=12
for view in start center finish; do
  (
    for part in 0 1;do
      CARD="$card" bash code/fast_gpu.sh code/phase_video.py "$view" "$part" >"logs/phase_3gpu_${view}_${part}.log" 2>&1
    done
  ) &
  pids+=("$!")
  echo "$view card $card"
  card=$((card+1))
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1;done
tail -n2 logs/phase_3gpu*.log
if [[ $rc == 0 ]];then echo DONE;fi
exit "$rc"
