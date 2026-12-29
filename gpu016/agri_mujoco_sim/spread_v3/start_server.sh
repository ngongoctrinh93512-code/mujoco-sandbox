#!/usr/bin/env bash
set -e
cd /data/agri_mujoco_sim/spread_v3
for pid in $(pgrep -f "server_3d.py" || true); do
  if [ "$pid" != "$$" ]; then kill "$pid" 2>/dev/null || true; fi
done
sleep 0.5
setsid env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /data/bamboo_mujoco_sim/.venv/bin/python -u /data/agri_mujoco_sim/spread_v3/server_3d.py \
  --host 127.0.0.1 --port 8898 \
  > /data/agri_mujoco_sim/spread_v3/logs/server_3d.log 2>&1 < /dev/null &
sleep 2
cat /data/agri_mujoco_sim/spread_v3/logs/server_3d.log
curl -fsS http://127.0.0.1:8898/api/health
echo ""
