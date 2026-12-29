set -euo pipefail
test -z "$CUDA_VISIBLE_DEVICES"
test ! -e logged
mkdir logged
export P
for rid in R7875193180 R4511853386;do
  for event in '5 0 1' '5 1 1' '16 1 1' '25 1 1' '5 0 2' '5 2 2';do echo "$rid $event";done
done | xargs -n4 -P "${N_WORKERS:-3}" bash -ec '
  echo START "$@"
  "$P" -Bu probe.py "$1" "$2" "$3" "$4" logged/"$4" >logged/"$1"_"$2"_"$3"_"$4".log
  echo END "$@"
' _
echo DONE
