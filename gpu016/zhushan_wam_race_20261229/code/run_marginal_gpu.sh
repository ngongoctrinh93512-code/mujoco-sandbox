#!/usr/bin/env bash
set -euo pipefail
pids=()
card=4
for view in start center finish; do
 for part in 0 1; do
   CARD="$card" bash code/fast_gpu.sh code/marginal_video.py "$view" "$part" >"logs/marginal_${view}_${part}.log" 2>&1 &
   pids+=("$!")
   echo "started $view $part card $card"
   card=$((card+1))
 done
done
rc=0
for job in "${pids[@]}"; do wait "$job" || rc=1; done
tail -n2 logs/marginal_*.log
exit "$rc"
