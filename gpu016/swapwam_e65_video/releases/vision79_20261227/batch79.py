import os,sys,subprocess,csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
run,host,out=sys.argv[1:]
ids=[r['case'] for r in csv.DictReader(open(Path(run)/'jobs.csv')) if r['host']==host]
assert len(ids)=={'14':23,'16':25}[host]
cases=[(i,a) for i in ids for a in (['tags','prior','blank'] if i[:4] in ('R338','R446','R092','R472') else ['tags','prior'])]
assert len(cases)==2*len(ids)+2
def go(pair):
    i,a=pair
    return subprocess.call([sys.executable,'-Bu',str(Path(run)/'run79.py'),i,a,out])
print(host,len(cases),'runs',flush=True)
with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:
    status=list(pool.map(go,cases))
print('closed',len(status),'failed scripts',sum(bool(s) for s in status),flush=True)
assert not any(status)
