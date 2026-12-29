#!/bin/bash
set -euo pipefail
mkdir -p /data/zh_dji_pool/from_tos/115_legacy_parquet /data/zh_dji_pool/from_tos/121_legacy /data/zh_dji_pool/from_tos/121_legacy_extracted
/usr/local/bin/tosutil cp -r -u -j=4 tos://truckops-backup/dji_10hz_relay/115_legacy_parquet/ /data/zh_dji_pool/from_tos/115_legacy_parquet/ >> /data/dji_agras_db_20261219/append_legacy.log 2>&1 || true
/usr/local/bin/tosutil cp -r -u -j=4 tos://truckops-backup/dji_10hz_relay/121_legacy/ /data/zh_dji_pool/from_tos/121_legacy/ >> /data/dji_agras_db_20261219/append_legacy.log 2>&1 || true
for tf in /data/zh_dji_pool/from_tos/121_legacy/*.tar.gz /data/zh_dji_pool/from_tos/121_legacy/121_legacy/*.tar.gz; do
  [ -f "$tf" ] || continue
  bn=$(basename "$tf")
  if [ ! -f "/data/zh_dji_pool/from_tos/121_legacy_extracted/.${bn}.ok" ]; then
    tar -C /data/zh_dji_pool/from_tos/121_legacy_extracted -xzf "$tf" && touch "/data/zh_dji_pool/from_tos/121_legacy_extracted/.${bn}.ok"
  fi
done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/data/bamboo_mujoco_sim/.venv/bin/python -u /data/dji_agras_db_20261219/build_unified_db.py >> /data/dji_agras_db_20261219/append_legacy.log 2>&1
/data/bamboo_mujoco_sim/.venv/bin/python -u /data/dji_agras_db_20261219/verify_database.py >> /data/dji_agras_db_20261219/append_legacy.log 2>&1
echo "[$(date "+%F %T")] APPEND_LEGACY_COMPLETE" >> /data/dji_agras_db_20261219/append_legacy.log
