#!/bin/bash
set -eu
export CUDA_VISIBLE_DEVICES='' BRANCHES_PER_SITE=2
mkdir -p cmdp_branch4
pids=()
for s in A0009_S0026 A0034_S0081 A0058_S0132;do
    python -u code/cmdp_branch4.py "$s" & pids+=($!)
done
failed=0
for pid in "${pids[@]}";do wait "$pid" || failed=1; done
exit "$failed"
