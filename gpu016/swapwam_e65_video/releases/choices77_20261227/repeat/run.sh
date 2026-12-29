#!/bin/sh
set -eu
cd "$(dirname "$0")"
for task in observe score retime verify audit_clock uncertainty; do
  python3 -Bu "$task.py"
done
shasum -a 256 -c SHA256SUMS
