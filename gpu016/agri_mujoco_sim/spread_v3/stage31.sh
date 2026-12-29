#!/bin/bash
set -eu
cd /data/agri_mujoco_sim/spread_v3
pid=$(cat logs/server31_18898.pid)
if [[ "$(ps -p "$pid" -o args=)" == *"spread_v3/server31.py --host 127.0.0.1 --port 18898" ]];then
 kill -TERM "$pid"
 sleep 1
fi
bash run31.sh 18898
