#!/bin/bash
set -eu
cd /data/agri_mujoco_sim/spread_v3
curl -fsS --max-time 4 http://127.0.0.1:18898/api/health|grep -q 'Agri-Spread 3.1'
pid=714110
if [[ "$(ps -p "$pid" -o args=)" != '/data/bamboo_mujoco_sim/.venv/bin/python -u /data/agri_mujoco_sim/spread_v3/server_3d.py --host 127.0.0.1 --port 8898' ]];then exit 2;fi
kill -TERM "$pid"
for i in {1..40};do if ! ss -Hltn "sport = :8898"|grep -q .;then break;fi;sleep .25;done
if ! bash run31.sh 8898;then
 if ! ss -Hltn "sport = :8898"|grep -q .;then
  setsid env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /data/bamboo_mujoco_sim/.venv/bin/python -u /data/agri_mujoco_sim/spread_v3/server_3d.py --host 127.0.0.1 --port 8898 >>logs/server_3d.log 2>&1 </dev/null &
 fi
 exit 1
fi
