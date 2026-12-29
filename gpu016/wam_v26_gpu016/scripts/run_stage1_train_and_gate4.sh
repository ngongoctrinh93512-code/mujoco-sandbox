#!/bin/bash
set -euo pipefail
R=/data/wam_v26_gpu016
LOG="$R/logs/stage1_train_gate4.log"
log(){ echo "[$(date -u "+%F %T UTC")] $*" | tee -a "$LOG"; }

log "=== STEP 3/4: Stage 1 4-GPU 256-Step Pilot Ablation (M1-M4 on GPU 0-3, NEVER GPU 11!) ==="
declare -A ARM_GPU=( ["M1_WAM_Full17f"]=0 ["M2_NoVision"]=1 ["M3_RGB1f"]=2 ["M4_BC_MFRL"]=3 )
PIDS=()
for arm in M1_WAM_Full17f M2_NoVision M3_RGB1f M4_BC_MFRL; do
  g=${ARM_GPU[$arm]}
  CARD=$g CPUS=8 CNAME="wam_v26_s1_${arm}" \
    bash "$R/scripts/run_gpu.sh" /wam/src/train_eval_stage1_v26.py --arm "$arm" --steps 256 --backbone fast_latent \
    >> "$R/logs/stage1_${arm}.log" 2>&1 &
  PIDS+=($!)
done
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
test "$FAIL" -eq 0 || { log "FATAL: One or more Stage 1 training arms failed!"; exit 1; }
log "Stage 1 4-GPU 256-Step Pilot COMPLETE!"

log "=== STEP 4/4: Stage 1 Gate 4 Real-Vision Closed-Loop (3080Ti API + Frozen v2.6 + GPU 0) ==="
sleep 2
set -a
source /root/.config/zhushan-render/api.env
set +a
/data/bamboo_mujoco_sim/.venv/bin/python "$R/src/gate4_real_vision_closedloop.py" --n-trials 6 --gpu 0 \
  >> "$R/logs/stage1_gate4.log" 2>&1
log "Stage 1 Gate 4 Real-Vision Closed-Loop COMPLETE!"

for g in 0 1 2 3; do
  bash "$R/scripts/guard_gpu_016.sh" $g >> "$LOG" 2>&1 || true
done
touch "$R/out/stage1/STAGE1_PIPELINE_DONE"
log "=== ALL STAGE 1 GATES COMPLETE ==="
