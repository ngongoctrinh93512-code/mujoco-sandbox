#!/bin/bash
set -eu
umask 077
cd /data/bamboo_mujoco_sim/v4/logstudy/v43
python3 /data/zh_dji_session41/status_summary.py > capture.tmp
mv capture.tmp capture.json
tar -czf - capture.json ablations.csv by_account.csv dynamics_scores.csv dynamics_cases.csv live_summary.csv live_cases.csv bamboo_summary.csv bamboo_detail.csv audit.log
