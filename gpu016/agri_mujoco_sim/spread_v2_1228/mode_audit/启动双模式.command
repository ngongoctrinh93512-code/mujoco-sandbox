#!/bin/zsh
cd "${0:A:h}/.."
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
url=http://127.0.0.1:8896
if curl -sf "$url/health" | grep -q mujoco; then
  open "$url/"
  exit
fi
if [[ ! -x .venv/bin/python ]]; then
  echo '未找到 MuJoCo 本地环境，请先按交接说明配置。'
  exit 1
fi
( for ((i=1;i<=60;i++)); do
    if curl -sf "$url/health"|grep -q mujoco; then open "$url/";break;fi
    sleep 0.3
  done ) &
exec .venv/bin/python -u mode_audit/serve.py
