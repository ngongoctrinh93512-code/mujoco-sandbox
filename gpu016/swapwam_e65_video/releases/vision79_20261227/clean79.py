import os,sys,csv,subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
run,host,out=sys.argv[1:]
ids=[r["case"] for r in csv.DictReader(open(Path(run)/'jobs.csv')) if r['host']==host]
assert len(ids)=={'14':23,'16':25}[host]
cases=[(i,a,out) for i in ids for a in (['tags','blank'] if i[:4] in ('R338','R446','R092','R472') else ['tags'])]
if host=='16':cases.append(('R3389476488','tags',out+'_mass','55'))
def go(pair):
    return subprocess.call([sys.executable,'-Bu',str(Path(run)/'run79.py'),*pair])
print(host,len(cases),'runs',flush=True)
with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:
    status=list(pool.map(go,cases))
print('closed',len(status),'failed scripts',sum(bool(s) for s in status),flush=True)
assert not any(status)
