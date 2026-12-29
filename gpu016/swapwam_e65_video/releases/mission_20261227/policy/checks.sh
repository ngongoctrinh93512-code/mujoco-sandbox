#!/bin/bash
set -eu
test -z "$CUDA_VISIBLE_DEVICES"
dest=$1
mkdir "$dest"
for tag in keep fixed adaptive save; do
 for rid in R7875193180 R4511853386; do
   echo "$rid $tag"
 done
done |xargs -P "${N_WORKERS:-2}" -n 2 bash -ec '"$0" -Bu benchmark.py "$2" "$3" "$1"' "$P" "$dest"
echo ALL_OK
