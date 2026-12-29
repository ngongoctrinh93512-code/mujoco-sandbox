#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/fp_bunds_imagery_20261209"
INF="$ROOT/inference"
LOGDIR="$ROOT/logs"
PY_CPU="$ROOT/env/bund_cpu/bin/python"
mkdir -p "$LOGDIR"

echo "=== [$(date '+%F %T')] Checking GPU ixsmi before Step B ==="
docker exec test1 /usr/local/corex-4.4.0/bin/ixsmi

echo "=== [$(date '+%F %T')] Launching 2025 z17 inference on GPU 10 (shard 0) & GPU 11 (shard 1) ==="
docker exec -e CUDA_VISIBLE_DEVICES=10 test1 python3 -u "$INF/batch_infer_bunds_z17.py" \
  --year 2025 --max-tier 2 --shard 0 --shards 2 --batch 25 > "$LOGDIR/z17_infer_2025_shard0.log" 2>&1 &
PID25_0=$!
docker exec -e CUDA_VISIBLE_DEVICES=11 test1 python3 -u "$INF/batch_infer_bunds_z17.py" \
  --year 2025 --max-tier 2 --shard 1 --shards 2 --batch 25 > "$LOGDIR/z17_infer_2025_shard1.log" 2>&1 &
PID25_1=$!

wait "$PID25_0"
wait "$PID25_1"
echo "=== [$(date '+%F %T')] Finished 2025 z17 inference ==="

echo "=== [$(date '+%F %T')] Checking GPU ixsmi before 2022 z17 inference ==="
docker exec test1 /usr/local/corex-4.4.0/bin/ixsmi

echo "=== [$(date '+%F %T')] Launching 2022 z17 inference on GPU 10 (shard 0) & GPU 11 (shard 1) ==="
docker exec -e CUDA_VISIBLE_DEVICES=10 test1 python3 -u "$INF/batch_infer_bunds_z17.py" \
  --year 2022 --max-tier 2 --shard 0 --shards 2 --batch 25 > "$LOGDIR/z17_infer_2022_shard0.log" 2>&1 &
PID22_0=$!
docker exec -e CUDA_VISIBLE_DEVICES=11 test1 python3 -u "$INF/batch_infer_bunds_z17.py" \
  --year 2022 --max-tier 2 --shard 1 --shards 2 --batch 25 > "$LOGDIR/z17_infer_2022_shard1.log" 2>&1 &
PID22_1=$!

wait "$PID22_0"
wait "$PID22_1"
echo "=== [$(date '+%F %T')] Finished 2022 z17 inference ==="

echo "=== [$(date '+%F %T')] Aggregating Sample A 2025 & 2022 (200m & 100m, Rice-Prior Guard + Pure-Farmland QA) ==="
"$PY_CPU" -W ignore "$INF/aggregate_cells.py" \
  --year 2025 \
  --labels-dir "$ROOT/bund_labels_z17/2025/18" \
  --raw-dir "$ROOT/tiles/jl1_2025_z17/17" \
  --raw-zoom 17 \
  --cell-ids-parquet "$ROOT/panel/panel_sampleA.parquet" \
  --out-prefix cell \
  --workers 48

"$PY_CPU" -W ignore "$INF/aggregate_cells.py" \
  --year 2022 \
  --labels-dir "$ROOT/bund_labels_z17/2022/18" \
  --raw-dir "$ROOT/tiles/jl1_2022_z17/17" \
  --raw-zoom 17 \
  --cell-ids-parquet "$ROOT/panel/panel_sampleA.parquet" \
  --out-prefix cell \
  --workers 48

echo "=== [$(date '+%F %T')] Detecting bund change (2022 vs 2025) + generating 50 pos/50 neg QA cards ==="
"$PY_CPU" -W ignore "$INF/detect_bund_change.py" \
  --prefix cell \
  --raw-zoom 17 \
  --raw22-dir "$ROOT/tiles/jl1_2022_z17/17" \
  --raw25-dir "$ROOT/tiles/jl1_2025_z17/17" \
  --lbl22-dir "$ROOT/bund_labels_z17/2022/18" \
  --lbl25-dir "$ROOT/bund_labels_z17/2025/18" \
  --qa-dir "$INF/qa/change_z17" \
  --n-pos 50 \
  --n-neg 50

echo "=== [$(date '+%F %T')] Step B COMPLETE ==="
