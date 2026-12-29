#!/bin/bash
set -euo pipefail
run_arm() {
  local card="$1"
  local arm="$2"
  for sd in 2601 2602 2603; do
    CARD="$card" CPUS=6 MEM=48g CNAME="wam_lad545_${arm}_${sd}"       bash /data/wam_v26_gpu016/scripts/run_gpu.sh /wam/src/train_eval_stage2_full.py         --arm "$arm" --seed "$sd" --steps 1024         --data-dir /wam/data/full_545_v26         --out-root /wam/out/stage2_545_ladder       >> "/data/wam_v26_gpu016/logs/ladder_545/${arm}.log" 2>&1
  done
  echo "ARM_DONE ${arm}"
}
run_arm 8  M1_WAM_Full17f &
run_arm 9  M3_RGB1f &
run_arm 12 M4_BC_MFRL &
run_arm 13 M2_NoVision &
wait
echo "LADDER_545_ALL_12_DONE"
