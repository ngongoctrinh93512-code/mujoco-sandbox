import sys,os,json,subprocess,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from batch83 import plan
s=Path('run/drive84_legacy.py').read_text()
s=s[:s.index('        ref=Path(')]+'''        diff=[]
'''+s[s.index('        meter=h.env.e.audit81'):]
Path('run/drive84_extend.py').write_text(s)
host=int(sys.argv[1])
rows=json.load(open('../chrono/choices.json'))
items=[(r['case'],a,k) for r in rows if r['host']==host and r['case'] not in plan()[1] for a,k in [('bend','13'),('fast','11')]]
def go(row):
    if (Path('forward')/('_'.join(row[:2])+'.json')).exists():return 0
    return subprocess.call([sys.executable,'-Bu','run/drive84_extend.py',*row,'forward'])
while not Path('legacy.log').exists() or 'finished 32 errors 0' not in Path('legacy.log').read_text():
    if 'finished 32 errors' in Path('legacy.log').read_text():sys.exit(1)
    time.sleep(3)
print('queued',len(items),flush=True)
with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as p:res=list(p.map(go,items))
print('finished',len(items),'errors',sum(bool(c) for c in res),flush=True)
assert not any(res)
