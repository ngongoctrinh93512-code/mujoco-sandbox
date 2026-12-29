import os,sys,csv,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
run,host,profile,out=sys.argv[1:]
ids=[r['case'] for r in csv.DictReader(open(Path(run)/'jobs.csv')) if r['host']==host]
assert len(ids)=={'14':23,'16':25}[host]
if '--' in profile:raise ValueError
def go(i):
    return subprocess.call([sys.executable,'-Bu',str(Path(run)/'run81.py'),i,profile,out])
print(host,profile,len(ids),'runs',flush=True)
with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:
    status=list(pool.map(go,ids))
print('closed',len(status),'failed scripts',sum(bool(s) for s in status),flush=True)
assert not any(status)
