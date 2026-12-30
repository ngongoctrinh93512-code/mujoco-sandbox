#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/data/bamboo_mujoco_sim/.venv/bin/python}
MJ=$("$PY" -B -c 'import pathlib,mujoco; print(pathlib.Path(mujoco.__file__).parent)')
TMPDIR=$PWD g++ -std=c++17 -O3 -fPIC -shared -I"$MJ/include" flight.cpp "$MJ"/libmujoco.so.* -Wl,-rpath,"$MJ" -o flight.so.tmp
mv flight.so.tmp flight.so
