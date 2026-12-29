#!/bin/bash
set -euo pipefail
echo "=== [$(date -u)] STEP 1/2: Encode Newly Synced Flights (441 -> 477+) ==="
/data/bamboo_mujoco_sim/.venv/bin/python3 /data/wam_v26_gpu016/src/build_stage2_full_dataset.py
mkdir -p /data/wam_v26_gpu016/logs/vae_enc_full /data/wam_v26_gpu016/logs/dit5b
GPUS=(0 1 2 3 4 5 6 7)
N=${#GPUS[@]}
for idx in "${!GPUS[@]}"; do
  g="${GPUS[$idx]}"
  CARD="$g" CPUS=4 MEM=48g CNAME="wam_vaefull_s${idx}" \
    bash /data/wam_v26_gpu016/scripts/run_gpu.sh /wam/src/vae_encode_v26.py \
      --shard-idx "$idx" --num-shards "$N" --batch-size 8 \
      --keep-all-hist-steps \
      --manifest /wam/data/full_v26/full_v26_windows.jsonl \
      --out-dir /wam/data/full_v26/latents_5t \
      > "/data/wam_v26_gpu016/logs/vae_enc_full/shard_${idx}.log" 2>&1 &
done
wait
echo "=== [$(date -u)] ENCODED_COUNT=$(ls /data/wam_v26_gpu016/data/full_v26/latents_5t/*.pt | wc -l) ==="

echo "=== [$(date -u)] STEP 2/2: 8-GPU DDP F49 Dual-Physics Stage-2B (240 steps, 7-rank parallel eval) ==="
CARDS=0,1,2,3,4,5,6,7 CPUS=64 MEM=384g CNAME=wam_dit5b_f49_s2b \
  bash /data/wam_v26_gpu016/scripts/run_multi_gpu.sh /wam/src/train_f49_dual_physics_stage2b.py \
    --data-dir /wam/data/full_v26 \
    --wan5b-dir /wam/assets/Wan2.2-TI2V-5B-BF16/transformer \
    --resume-ckpt /wam/out/dit5b_full_stage2a_441_snapshot/wam_dit5b_lora.pt \
    --out-dir /wam/out/dit5b_full \
    --steps 240 --batch-size 4 --grad-accum 2 --lr 1.2e-4 \
    --ode-steps-eval 2 --eval-max-windows 1600 --seed 2649
echo "=== [$(date -u)] F49_STAGE2B_8GPU_ALL_DONE ==="
