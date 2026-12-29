"""Paired unloading perturbations, identical state up to descent. No solver or release condition edits."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,json,shutil,subprocess
import numpy as np
from fit83 import read,check
def setup(arm,orig,cm):
    dest=Path(arm)
    if not dest.exists():shutil.copytree(orig,dest,symlinks=True)
    s=Path(orig,'observe81.py').read_text()
    a="    a='        damping_weight = 1.0'"
    assert s.count(a)==1
    s=s.replace(a,"""    for a in ('                z_touch = pad_A_gz + self._uav_to_bundle_dz + 0.12','                z_slack = pad_A_gz + self._uav_to_bundle_dz - 0.12'):
        assert s.count(a)==1,a
        s=s.replace(a,'''                pad_A_gz+=OFFSET
                pad_bundle_agl-=OFFSET
'''+a)
""".replace('OFFSET',str(cm/100))+a)
    (dest/'observe81.py').write_text(s)
def run(job):
    i,arm=job
    p=Path('stress88runs')/(i+'_'+arm+'.json')
    if not p.exists():subprocess.run([sys.executable,'-Bu',arm+'/verify87.py',i,arm,'00','stress88runs'],check=True)
    r=read(p);check(r)
    ref=Path('early87')/(i+'_ramp.json')
    b=read(ref)
    assert r['spec']==b['spec'] and r['initial_hash']==b['initial_hash'] and r['records'][:2]==b['records'][:2]
    x=np.load(p.with_suffix('.npz'))['rows'];y=np.load(ref.with_suffix('.npz'))['rows']
    start=np.where(y[:,1]==4)[0][0]
    assert np.array_equal(x[:start+1],y[:start+1]),(i,arm,start)
    return i,arm,r['metrics']['finished'],r['metrics']['failure'],r['judge85']['accepted']
if __name__=='__main__':
    jobs=[]
    ids=[q['case'] for q in read('../choices.json') if q['host']==int(sys.argv[1])]
    assert len(ids)==9
    for cm in (-30,30):
        for mode,orig in [('base','ramp87'),('bias','support87')]:
            arm=mode+('lo' if cm<0 else 'hi')+'88'
            setup(arm,orig,cm);jobs.extend((i,arm) for i in ids)
    with ThreadPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:
        res=list(pool.map(run,jobs))
    print('stressed',len(res),'mismatches',sum(q[2]!=q[4] for q in res),'failed',[q for q in res if not q[2]],flush=True)
