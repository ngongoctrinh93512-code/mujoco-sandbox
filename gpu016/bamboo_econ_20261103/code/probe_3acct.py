import json
import os

base = "/data/sc_diaoyun_3acct_20261103/raw/"
res = {}
for acct in sorted(os.listdir(base)):
    p = os.path.join(base, acct)
    if not os.path.isdir(p):
        continue
    files = []
    for root, _, fs in os.walk(p):
        for f in fs:
            files.append(os.path.relpath(os.path.join(root, f), p))
    res[acct] = {"n_files": len(files), "sample": sorted(files)[:8]}
print(json.dumps(res, ensure_ascii=False, indent=1))
