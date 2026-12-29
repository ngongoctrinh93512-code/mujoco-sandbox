#!/usr/bin/env bash
set -euo pipefail
EXP=/data/bamboo_mujoco_sim/zhushan_env/experiments/aerolift_v23_radar_qstd_20261226
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/data/bamboo_mujoco_sim
echo "[STAGE 1/2] Preparing 20Hz onboard-sensor dataset (real 10Hz DJI + 24x 500Hz MuJoCo train-only rollouts)..."
/data/bamboo_mujoco_sim/.venv/bin/python -u $EXP/prepare_tension_radar_20hz_dataset.py
echo "[STAGE 2/2] Training 3-seed TensionRadar-20Hz-Residual on BI-V150 GPU 2..."
docker rm -f aerolift-v23-gpu2 >/dev/null 2>&1 || true
docker run --rm --name aerolift-v23-gpu2   --device=/dev/iluvatar2 --cpus=6 --memory=24g   -e LD_LIBRARY_PATH=/usr/local/corex/lib64:/usr/local/lib   -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1   -v /data/bamboo_mujoco_sim:/data/bamboo_mujoco_sim:rw   corex:4.3.0   python3 -u $EXP/train_tension_radar_20hz_gpu.py --dataset $EXP/tension_radar_20hz_dataset.npz --out-dir $EXP --epochs 100 --batch-size 1024
echo "[PIPELINE DONE] GPU 2 TensionRadar-20Hz completed!"
