"""Independent causal two-factor speed experiment; preserve E91 for each baseline."""
import os,sys,shutil,subprocess,json,hashlib
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from joint91 import roster
from audit93 import extract
from fit83 import check,read
def setup(arm):
    p=Path('seg98_'+arm)
    if p.exists():
        assert (p/'source98.py').read_bytes()==Path(__file__).read_bytes()
        return
    shutil.copytree('joint91',p,symlinks=True)
    file=p/'plant.py';s=file.read_text()
    key='            v=np.clip(np.interp(lead,GRID,self.track[leg,:,2])+e._edit[0],4.,self.caps[tag])'
    assert s.count(key)==1
    addition="""
            if leg==1 and e._phase=='CLIMB_CRUISE_TO_A' and e._is_loaded:
                x98=float(pos[0])
                early98=float(np.clip(min((self.d-x98-10.)/25.,(x98-250.)/40.),0.,1.))
                late98=float(np.clip(min((175.-x98)/35.,(x98-10.)/20.),0.,1.))
                diff98=%d*early98-%d*late98
                tgt98=float(np.clip(np.interp(lead,GRID,self.track[leg,:,2])+e._edit[0]+diff98,4.,self.caps[tag]))
                if abs(tgt98-v)>1.e-7:
                    tr98=e.audit81.trace81
                    if not tr98 or e._t_s-tr98[-1][0]>=.09999:
                        tr98.append([e._t_s,x98,v,tgt98,self.caps[tag]])
                    v=tgt98"""%(int(arm in ('early','both')),int(arm in ('late','both')))
    file.write_text(s.replace(key,key+addition))
    file=p/'verify91.py';s=file.read_text();key='a.update(seating=';assert s.count(key)==1
    file.write_text(s.replace(key,'a.update(trace98=meter.trace81,seating='))
    shutil.copyfile(__file__,p/'source98.py')
def run(job):
    i,arm=job
    p=Path('runs98')/(i+'_'+arm+'.json')
    b=Path('combined91runs')/(i+'_joint.json')
    if not p.exists():subprocess.run([sys.executable,'-Bu','seg98_'+arm+'/verify91.py',i,arm,'00','runs98'],check=True)
    r,base=read(p),read(b);check(r);check(base)
    assert r['spec']==base['spec'] and r['initial_hash']==base['initial_hash'] and r['records'][:2]==base['records'][:2]
    x,y=[np.load(f.with_suffix('.npz'))['rows'] for f in (p,b)]
    t=r['trace98']
    if not t:assert np.array_equal(x,y) and r['log']==base['log'] and r['metrics']==base['metrics']
    else:
        u=x[x[:,0]<t[0][0]-1.e-6]
        assert len(u)>0 and np.array_equal(u,y[:len(u)])
        for ts,d,v,z,cap in t:
            assert 4.<=z<=cap and abs(z-v)<=1.00001
            if z>v:assert d>250. and arm!='late'
            if z<v:assert 10.<d<175. and arm!='early'
    a=extract(p);a['trigger_n']=len(t)
    print('validated',i,arm,len(t),a['success'],round(a['wh'],3),flush=True)
    return a
if __name__=='__main__':
    host=int(sys.argv[1]);tasks=[i for i,late in roster(host)]
    arms=['both','early','late']
    for arm in arms:setup(arm)
    jobs=[(i,k) for k in arms for i in tasks];assert len(jobs)==72
    if len(sys.argv)>2:jobs=[(i,k) for k in arms for i in [tasks[0],tasks[-1]]]
    with ThreadPoolExecutor(max_workers=int(os.getenv('N_WORKERS','10'))) as pool:rows=list(pool.map(run,jobs))
    Path('audit98'+str(host)+('_test' if len(jobs)<72 else '')+'.json').write_text(json.dumps(rows,allow_nan=False,default=lambda v:v.item()))
    print('verified',len(rows),sum(v['success'] for v in rows),flush=True)
