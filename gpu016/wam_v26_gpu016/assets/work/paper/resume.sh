#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
umask 077
for i in 1 2 3; do
  date -u
  if ../.venv/bin/python -Bu mirror.py; then
    date -u
    exit 0
  fi
  echo "Resume attempt $i failed"
  sleep 45
done
exit 1
