"""Post-hoc diagnostic on both fixed alternatives suggested by the most common learned actions."""
from batch83 import plan
import sys,os,subprocess
from concurrent.futures import ThreadPoolExecutor
host=sys.argv[1]
items=[(i,'back' if k=='10' else 'bend',k) for i in plan()[1][int(host=='14')::2] for k in ('10','13')]
def go(row):return subprocess.call([sys.executable,'-Bu','run/drive83.py',*row,'extra'])
assert len(items)==16
with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as p:res=list(p.map(go,items))
print('finished',len(items),'errors',sum(bool(c) for c in res))
assert not any(res)
