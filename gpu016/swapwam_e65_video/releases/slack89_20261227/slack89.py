"""Loaded return: allow extra cable slack after a sustained unloading indication."""
import os,sys,json,shutil,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from fit83 import check,read
def prepare(arm,metres):
    dst=Path(arm)
    if not dst.exists():shutil.copytree('run',dst,symlinks=True)
    p=dst/'observe81.py';s=Path('run/observe81.py').read_text()
    key="    a='        damping_weight = 1.0'";assert s.count(key)==1
    s=s.replace(key,"""    a='                z_slack = pad_A_gz + self._uav_to_bundle_dz - 0.12'
    assert s.count(a)==1
    s=s.replace(a,a+'''
                if self._is_loaded:
                    g89=self.audit81
                    if not hasattr(g89,'slack'):g89.slack=0.
                    if g89.low is not None and g89.slot-g89.low>=3 and abs(uav_vel[2])<1.0:
                        g89.slack=min(METRES,g89.slack+dt*.40)
                    z_slack-=g89.slack''')
""".replace('METRES',str(metres))+key)
    p.write_text(s)
    s=Path('run/verify85.py').read_text()
    assert s.count('a.update(judge85=judge,world=')==1
    (dst/'verify89.py').write_text(s.replace('a.update(judge85=judge,world=',"""a.update(slack=getattr(meter,'slack',0.),judge85=judge,world="""))
def go(job):
    i,arm=job
    p=Path('slack89runs')/(i+'_'+arm+'.json')
    if not p.exists():subprocess.run([sys.executable,'-Bu',arm+'/verify89.py',i,arm,'00','slack89runs'],check=True)
    r=read(p);check(r)
    b=Path('control')/(i+'_keep.json');old=read(b)
    assert r['spec']==old['spec'] and r['initial_hash']==old['initial_hash'] and r['records'][:2]==old['records'][:2]
    x=np.load(p.with_suffix('.npz'))['rows'];y=np.load(b.with_suffix('.npz'))['rows']
    j=np.where(y[:,1]==5)[0][0]
    assert np.array_equal(x[:j+151],y[:j+151])
    return i,arm,r['slack'],r['metrics']['failure'],r['judge85']['accepted']
if __name__=='__main__':
    jobs=[]
    for arm,m in [('short89',.4),('long89',.8)]:
        prepare(arm,m)
        jobs.extend((q['case'],arm) for q in read('../choices.json') if q['host']==int(sys.argv[1]))
    assert len(jobs)==18
    with ThreadPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:res=list(pool.map(go,jobs))
    print('checked',len(res),'failures',[q for q in res if not q[-1]])
