from pathlib import Path
import sys,os,subprocess,json
from concurrent.futures import ThreadPoolExecutor
from batch83 import plan
root=Path('/data/swapwam_e65_video/releases/policy83_20261227')
s=Path('run/drive83.py').read_text()
a="        tmp=path.with_suffix('.partial')"
assert s.count(a)==1
s=s.replace(a,'''        import numpy as np,observe81
        ref=Path('/data/swapwam_e65_video/releases/policy83_20261227')/('extra' if arm in ('back','bend') else 'test')/path.name
        old=json.load(ref.open())
        diff=[k for k,v in json.loads(json.dumps(a,default=encode,allow_nan=False)).items() if k not in old or old[k]!=v]
        if diff: print("difference",path.name,diff,flush=True)
        meter=h.env.e.audit81
        a.update(diff=diff,events=meter.trace,kg=meter.kg,world=h.env.world79,intervention=getattr(meter,'changes',[]))
        np.savez_compressed(path.with_suffix('.npz'),rows=np.asarray(meter.rows,float).reshape(-1,len(observe81.cols.split())),cols=observe81.cols)
'''+a)
host,out=sys.argv[1:]
if out!='legacy':
    s=s.replace("Visual81(i,'base')","Visual81(i,'"+out+"')")
Path('run/drive84_'+out+'.py').write_text(s)
items=[(i,arm,k) for i in plan()[1][int(host=='14')::2] for arm,k in [('fast','11'),('bend','13'),('back','10'),('keep','00')]]
def go(row):
    if (Path(out)/('_'.join(row[:2])+'.json')).exists():return 0
    return subprocess.call([sys.executable,'-Bu','run/drive84_'+out+'.py',*row,out])
with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as p:res=list(p.map(go,items))
print('finished',len(items),'errors',sum(bool(c) for c in res),flush=True)
assert not any(res)
