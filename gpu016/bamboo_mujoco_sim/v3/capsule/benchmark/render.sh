set -eu
export LD_LIBRARY_PATH=$PWD/tools/final/libs/usr/lib/x86_64-linux-gnu
export SHOT=$1 TICK=$2 WIDTH=$3 SAMPLES=$4 TREES=$5
tools/final/blender -b -t 16 --python-exit-code 1 -P camera.py > "$1_$2.log" 2>&1
