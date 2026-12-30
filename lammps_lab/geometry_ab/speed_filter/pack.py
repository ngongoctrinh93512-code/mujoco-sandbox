"""Optional conversion of extract.py stdout to the speed-only archive."""
import base64
import json
import sys
import zlib
import numpy as np

arrays={}
for row in json.load(sys.stdin):
    for mode in ('on','off'):
        key=f"{row['label']}_{row['seed']}_{mode}"
        arrays[key]=np.frombuffer(zlib.decompress(base64.b64decode(row[mode+'_speeds'])),dtype='<f8')
assert len(arrays)==12
np.savez_compressed(sys.argv[1],**arrays)
