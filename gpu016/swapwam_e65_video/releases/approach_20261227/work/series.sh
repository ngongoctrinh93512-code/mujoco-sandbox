set -euo pipefail
test -z "$CUDA_VISIBLE_DEVICES"
test ! -e matched
mkdir matched
export P
for rid in R4511853386 R7875193180;do
  for event in 0 4; do
    for arm in fixed adaptive keep save;do echo "$rid $arm $event";done
  done
done | xargs -n3 -P "${N_WORKERS:-3}" bash -ec '
  while [ -e /proc/pressure/cpu ] && awk "NR==1 {split(\$2,a,\"=\"); exit !(a[2]>=1)}" /proc/pressure/cpu;do sleep 30;done
  echo START "$@"
  "$P" -Bu play.py "$1" "$2" "$3" matched >matched/"$1"_"$2"_"$3".log
  echo END "$@"
' _
echo DONE
