#!/usr/bin/env bash
set -euo pipefail
# Run once on gpu016 after local model freeze and before any result transfer.
test -f code/boost_lock.json
test ! -e boost_stage_one.log
N_WORKERS=${FIRST_WORKERS:-10} nice -n 15 python -Bu code/boost_sim.py --unshared >boost_stage_one.log 2>&1
python -Bu code/boost_wait.py boost_blind
test ! -e boost_stage_two.log
N_WORKERS=${SECOND_WORKERS:-10} nice -n 15 python -Bu code/boost_sim.py --shared >boost_stage_two.log 2>&1
echo 'both evaluation stages finished'
