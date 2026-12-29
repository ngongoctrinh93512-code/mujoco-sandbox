#!/usr/bin/env bash
# One-shot continuation of the active pinned mirror download on the server.
# A failed worker cannot silently promote a partial checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
exec 9>paper/upstream/verify.lock
flock -n 9
python_bin=.venv/bin/python
snapshot() {
  "$python_bin" -B paper/verify_release.py --quick --report paper/out/progress.json
}
complete() {
  "$python_bin" -B -c 'import json,sys
d=json.load(open("paper/out/progress.json"))["summary"]
sys.exit(int(d["counts"]["size_only"]!=d["n"]))'
}
if [[ "${1:-}" == "--after-download" ]]; then
  while true; do
    date -u
    snapshot
    if complete; then break; fi
    running=false
    for role in worker contexts; do
      file="paper/upstream/$role.pid"
      if [[ -f "$file" ]]; then
        pid=$(cat "$file")
        if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then running=true; fi
      fi
    done
    if ! "$running"; then
      echo "A mirror worker stopped with incomplete files. Inspect upstream/transfer.log."
      exit 3
    fi
    sleep 180
  done
else
  snapshot
  complete || { echo 'Incomplete download. Validation deferred.'; exit 3; }
fi
date -u
bash paper/launch.sh bash -ec '
  python3 -Bu verify_release.py --full --report /out/verification.json
  python3 -Bu check_cf.py --full --report /out/cf_verified.json
  python3 -Bu release_config.py --check-weights
'
echo "Release integrity, sample arrays and model tensor schemas checked. No training or numerical inference."
date -u
