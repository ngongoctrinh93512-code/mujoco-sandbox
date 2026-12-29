#!/bin/bash
set -euo pipefail
echo "=== [$(date -u)] STEP 1/2: Index & Wan2.2-VAE Encode Newly Synced Flights ==="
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

echo "=== [$(date -u)] STEP 2/2: 8-GPU DDP Full-Scale WAM-5B-DiT (lora_r=32, 960 steps) ==="
CARDS=0,1,2,3,4,5,6,7 CPUS=64 MEM=384g CNAME=wam_dit5b_full \
  bash /data/wam_v26_gpu016/scripts/run_multi_gpu.sh /wam/src/train_eval_dit5b_v26.py \
    --data-dir /wam/data/full_v26 \
    --wan5b-dir /wam/assets/Wan2.2-TI2V-5B-BF16/transformer \
    --out-dir /wam/out/dit5b_full \
    --max-train-flights 0 --max-val-flights 0 \
    --steps 960 --batch-size 4 --grad-accum 2 --lr 2.0e-4 \
    --lora-r 32 --lora-alpha 64 --ode-steps-eval 2 --eval-max-windows 1600 --seed 2601
echo "=== [$(date -u)] WS2_FULL_8GPU_DIT5B_ALL_DONE ==="
