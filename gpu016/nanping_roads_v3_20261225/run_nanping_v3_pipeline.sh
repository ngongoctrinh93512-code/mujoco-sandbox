#!/bin/bash
set -euo pipefail
ROOT=/data/nanping_roads_v3_20261225
LOG=$ROOT/pipeline_np_v3.log
exec > >(tee -a "$LOG") 2>&1

echo "============================================================"
echo "[$(date '+%F %T')] Waiting for Full-Quanzhou Stage B to finish (if still running)..."
while pgrep -f "step2_infer_quanzhou_z17_3gpu.py" >/dev/null 2>&1; do
    sleep 15
done

echo "[$(date '+%F %T')] Starting Full-Nanping 2025 Universal v3 3-GPU Pipeline (GPUs 9+10+11)"
CUDA_VISIBLE_DEVICES=9  python3 -u "$ROOT/step2_infer_nanping_z17_3gpu.py" --shard 0 --num-shards 3 --batch-size 12 &
P0=$!
CUDA_VISIBLE_DEVICES=10 python3 -u "$ROOT/step2_infer_nanping_z17_3gpu.py" --shard 1 --num-shards 3 --batch-size 12 &
P1=$!
CUDA_VISIBLE_DEVICES=11 python3 -u "$ROOT/step2_infer_nanping_z17_3gpu.py" --shard 2 --num-shards 3 --batch-size 12 &
P2=$!

FAIL=0
wait $P0 || FAIL=1
wait $P1 || FAIL=1
wait $P2 || FAIL=1
if [ "$FAIL" -ne 0 ]; then
    echo "PIPELINE_NP_V3_FAIL_STAGE_B"
    touch "$ROOT/PIPELINE_NP_V3_FAIL"
    exit 1
fi

echo "[$(date '+%F %T')] [STAGE C] Merging Full-Nanping BigTIFFs + 10-County Stats + QA Visuals..."
CUDA_VISIBLE_DEVICES=10 python3 -u "$ROOT/step3_merge_stats_and_qa_nanping_v3.py"
if [ $? -eq 0 ]; then
    touch "$ROOT/PIPELINE_NP_V3_DONE"
    echo "[$(date '+%F %T')] PIPELINE_NP_V3_DONE"
else
    touch "$ROOT/PIPELINE_NP_V3_FAIL"
    echo "[$(date '+%F %T')] PIPELINE_NP_V3_FAIL_STAGE_C"
    exit 1
fi
