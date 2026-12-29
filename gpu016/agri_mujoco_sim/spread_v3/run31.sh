#!/usr/bin/env bash
set -eu
cd /data/agri_mujoco_sim/spread_v3
port=${1:-8898}
case "$port" in 8898|18898) ;; *) exit 2;; esac
if curl -fsS --max-time 3 "http://127.0.0.1:$port/api/health" 2>/dev/null |grep -q 'Agri-Spread 3.1'; then echo "服务已在运行";exit 0; fi
if ss -Hltn "sport = :$port" |grep -q .;then echo "端口已占用，未停止其他进程";exit 1;fi
setsid env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /data/bamboo_mujoco_sim/.venv/bin/python -u /data/agri_mujoco_sim/spread_v3/server31.py --host 127.0.0.1 --port "$port" >>"logs/server31_$port.log" 2>&1 </dev/null &
echo "$!" > "logs/server31_$port.pid"
for n in {1..40}; do
 if curl -fsS --max-time 3 "http://127.0.0.1:$port/api/health" 2>/dev/null |grep -q 'Agri-Spread 3.1';then echo "Agri-Spread 3.1 ready at 127.0.0.1:$port";exit 0; fi
 sleep .3
done
tail -10 "logs/server31_$port.log";exit 1
