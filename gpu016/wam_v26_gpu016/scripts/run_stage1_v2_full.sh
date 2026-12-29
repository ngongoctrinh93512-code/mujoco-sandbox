#!/bin/bash
set -euo pipefail
R=/data/wam_v26_gpu016
LOG="$R/logs/stage1_v2_pipeline.log"
log(){ echo "[$(date -u "+%F %T UTC")] $*" | tee -a "$LOG"; }

log "=== STEP 1/3: 8-GPU 5-Step Causal WanVAE Latent Encoding (GPU 0-7, NEVER GPU 11!) ==="
PIDS=()
for g in 0 1 2 3 4 5 6 7; do
  CARD=$g CPUS=6 CNAME="wam_v26_vae5t_s${g}" \
    bash "$R/scripts/run_gpu.sh" /wam/src/vae_encode_v26.py --shard-idx $g --num-shards 8 --batch-size 8 \
      --out-dir /wam/data/pilot_50/latents_5t --keep-all-hist-steps \
    >> "$R/logs/vae5t_shard_${g}.log" 2>&1 &
  PIDS+=($!)
done
FAIL=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done
test "$FAIL" -eq 0 || { log "FATAL: 5t VAE encoding failed"; exit 1; }
log "8-GPU 5-Step Causal WanVAE Encoding COMPLETE: $(ls "$R/data/pilot_50/latents_5t/"*.pt | wc -l) flights!"

log "=== STEP 2/3: Stage 1 v2 4-GPU 256-Step Visual-Foresight Pilot (M1-M4 on GPU 0-3) ==="
sleep 2
declare -A ARM_GPU=( ["M1_WAM_Full17f"]=0 ["M2_NoVision"]=1 ["M3_RGB1f"]=2 ["M4_BC_MFRL"]=3 )
PIDS=()
for arm in M1_WAM_Full17f M2_NoVision M3_RGB1f M4_BC_MFRL; do
  g=${ARM_GPU[$arm]}
  CARD=$g CPUS=8 CNAME="wam_v26_s1v2_${arm}" \
    bash "$R/scripts/run_gpu.sh" /wam/src/train_eval_stage1_v26_v2.py --arm "$arm" --steps 256 \
    >> "$R/logs/stage1_v2_${arm}.log" 2>&1 &
  PIDS+=($!)
done
FAIL=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAIL=1; done
test "$FAIL" -eq 0 || { log "FATAL: Stage 1 v2 training failed"; exit 1; }
log "Stage 1 v2 4-GPU Pilot COMPLETE!"

log "=== STEP 3/3: Gate 4 v2 Real-Vision Closed-Loop Verification (3080Ti videos + Frozen v2.6 + GPU 0) ==="
sleep 2
/data/bamboo_mujoco_sim/.venv/bin/python "$R/src/gate4_real_vision_v2.py" --gpu 0 \
  >> "$R/logs/stage1_gate4_v2.log" 2>&1
log "Gate 4 v2 COMPLETE!"

for g in 0 1 2 3 4 5 6 7; do
  bash "$R/scripts/guard_gpu_016.sh" $g >> "$LOG" 2>&1 || true
done
touch "$R/out/stage1_v2/STAGE1_V2_DONE"
log "=== ALL STAGE 1 V2 GATES COMPLETE ==="
