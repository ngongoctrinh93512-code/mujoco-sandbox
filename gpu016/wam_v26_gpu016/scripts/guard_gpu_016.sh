#!/bin/bash
# Strict GPU Whitelist Guard for gpu016: {0..10, 12..15} ONLY. GPU 11 (pinewood nematode) STRICTLY FORBIDDEN!
set -euo pipefail
G="${1:-}"
if [[ "$G" == "cpu" ]]; then
  echo "[GPU016_GUARD][OK] CPU-only mode requested."
  exit 0
fi
if [[ "$G" == "11" ]]; then
  echo "[GPU016_GUARD][FATAL] GPU 11 is FORBIDDEN (pinewood nematode production service)!" >&2
  exit 99
fi
if ! [[ "$G" =~ ^([0-9]|10|12|13|14|15)$ ]]; then
  echo "[GPU016_GUARD][FATAL] GPU $G outside gpu016 whitelist {0..10,12..15}!" >&2
  exit 98
fi
MEM=$(LD_LIBRARY_PATH=/usr/local/corex-4.4.0/lib64 /usr/local/corex-4.4.0/bin/ixsmi --query-gpu=index,memory.used --format=csv,noheader \
  | awk -F"," -v g="$G" "\$1+0 == g+0 {gsub(/[^0-9]/,\"\",\$2); print \$2}")
if [[ -z "$MEM" ]]; then
  echo "[GPU016_GUARD][FATAL] Could not query ixsmi for GPU $G" >&2
  exit 97
fi
if (( MEM >= 500 )); then
  echo "[GPU016_GUARD][FATAL] GPU $G memory=${MEM} MiB >= 500 MiB (in use)!" >&2
  exit 96
fi
CONFLICT=$(docker ps --filter "label=owner=swapwam_v26_gpu016" --filter "label=gpu=$G" --format "{{.Names}}" | wc -l)
if (( CONFLICT > 0 )); then
  echo "[GPU016_GUARD][FATAL] Active swapwam_v26_gpu016 container already holds GPU $G!" >&2
  exit 95
fi
echo "[GPU016_GUARD][OK] gpu016 GPU $G verified clean: mem=${MEM} MiB (<500), 0 conflicts (GPU 11 untouched)."
