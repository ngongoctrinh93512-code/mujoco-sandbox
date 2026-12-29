#!/bin/bash
set -euo pipefail
R=/data/wam_v26_gpu016
LOG="$R/logs/stage01_pipeline.log"
log(){ echo "[$(date -u "+%F %T UTC")] $*" | tee -a "$LOG"; }

log "=== Waiting for VAE_AND_CODE_READY ==="
while [ ! -f "$R/staging/VAE_AND_CODE_READY" ]; do
  sleep 5
done
log "VAE_AND_CODE_READY detected!"

log "=== STEP 1/4: Stage 0 Wan2.2 VAE PSNR & Visual Reconstruction QA on GPU 0 ==="
CARD=0 CPUS=4 CNAME=wam_v26_stage0_vaeqa \
  bash "$R/scripts/run_gpu.sh" /wam/src/vae_encode_v26.py --qa-only >> "$R/logs/stage0_vaeqa.log" 2>&1
log "Stage 0 WanVAE QA PASSED: $(cat "$R/out/stage0/vae_recon_qa.json" | tr "\n" " ")"

log "=== STEP 2/4: Stage 1 8-GPU Parallel WanVAE Latent Encoding (GPU 0-7, NEVER GPU 11!) ==="
PIDS=()
for g in 0 1 2 3 4 5 6 7; do
  CARD=$g CPUS=6 CNAME="wam_v26_vae_s${g}" \
    bash "$R/scripts/run_gpu.sh" /wam/src/vae_encode_v26.py --shard-idx $g --num-shards 8 --batch-size 8 \
    >> "$R/logs/vae_shard_${g}.log" 2>&1 &
  PIDS+=($!)
done
FAIL=0
for pid in "${PIDS[@]}"; do
  wait "$pid" || FAIL=1
done
test "$FAIL" -eq 0 || { log "FATAL: One or more VAE encoding shards failed!"; exit 1; }
N_LAT=$(ls "$R/data/pilot_50/latents/"*.pt 2>/dev/null | wc -l)
log "8-GPU WanVAE Encoding COMPLETE: $N_LAT flights encoded!"

log "=== STEP 3/4: Stage 1 4-GPU 256-Step Pilot Ablation (M1-M4 on GPU 0-3) ==="
sleep 2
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

log "=== Verify GPUs 0-7 cleanly released (<500 MiB) ==="
for g in 0 1 2 3 4 5 6 7; do
  bash "$R/scripts/guard_gpu_016.sh" $g >> "$LOG" 2>&1 || true
done
touch "$R/out/stage1/STAGE1_PIPELINE_DONE"
log "=== ALL STAGE 0 + STAGE 1 GATES COMPLETE! ==="
