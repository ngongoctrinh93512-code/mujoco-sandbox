#!/bin/bash
set -eu
python -Bu - <<'PY'
import os,select,pathlib
try: fd=os.pidfd_open(1974870)
except ProcessLookupError:pass
else:select.select([fd],[],[])
d=pathlib.Path("panorama")
assert len(list(d.glob('out_*/A????_S????/done')))==60
PY
LD_LIBRARY_PATH=/usr/local/corex/lib /usr/local/corex/bin/ixsmi | tail -14
bash code/run_phase_gpu.sh
echo DONE
