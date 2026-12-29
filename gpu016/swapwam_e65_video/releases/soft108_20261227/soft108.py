from pathlib import Path
import os,sys,json,shutil,numpy as np,subprocess
from concurrent.futures import ThreadPoolExecutor
from joint91 import roster
from audit93 import extract
from fit83 import check,read
P=Path('soft108_double')
def setup():
    if P.exists():
        assert (P/'soft108.py').read_bytes()==Path(__file__).read_bytes()
        return
    shutil.copytree('plane107_double',P,symlinks=True)
    f=P/'plant.py';assert not f.is_symlink()
    s=f.read_text()
    # Only the replacement body, not the original search string.
    a='            z_lift+=self.rise106\n            vz_cap = min(v_up, 1.0 + 1.8 * min(1.0, self._phase_t / 1.0))'
    assert s.count(a)==1
    f.write_text(s.replace(a,a[:-1]+', 1.0 + 1.5 * max(0.,self._phase_t - 3.0))'))
    shutil.copyfile(__file__,P/'soft108.py')
def verify(x,y):
    check(x);check(y)
    for k in ('spec','world','ref_A','initial_hash','guard103','approach103','light103'):assert x[k]==y[k],(x['case'],k)
    assert x['records'][:2]==y['records'][:2]
    tr=x['plane107'];ps=x['pings105'];i=x['case']
    assert [a[0] for a in tr]==[p[0] for p in ps if p[1]]
    if tr:
        t0=tr[0][0]
        t=x['rise106'][0][0]
        n=int(t*4)
        assert ps[:int(t*5)]==y['pings105'][:int(t*5)] and x['log'][:n]==y['log'][:n]
        for slot,r,w,z,h,d in tr:
            u=np.clip((8.-r)/5.,0.,1.)
            assert abs(w-u*u*(3.-2.*u))<1.e-8 and (h is None)==(w==0.)
            assert abs(d-((1.-w)*z+w*(h or 0.)))<1.e-8 and abs(ps[slot][5]-d)<.00001
    else:assert x['metrics']==y['metrics'] and x['log']==y['log']
    dwell=0;prev=0.
    for t,sec,k,known,obs,gate,h,dc,value in x['rise106']:
        assert known==ps[k][4]
        if known:assert abs(obs-ps[k][6])<.00001
        dwell=dwell+1 if known and obs<gate and h>=-.5 else 0
        assert dc==dwell and prev<=value<=min(prev+.30001,6.)
        if value>prev:assert dc>=4
        prev=value
    return prev,sum(a[2]>0 for a in tr)
def one(i):
    p=Path('runs108')/(i+'_soft.json')
    if not p.exists():subprocess.run([sys.executable,'-Bu',str(P/'verify91.py'),i,'soft','00','runs108'],check=True)
    x=read(p);y=read(Path('runs107')/(i+'_plane.json'))
    prev,n=verify(x,y)
    a=extract(p);a.update(rise=prev,blended=n)
    print('validated',i,y['metrics']['failure'],a['success'],a['failure'],round(prev,3),n,round(a['wh'],2),flush=True)
    return a
if __name__=='__main__':
    host=int(sys.argv[1]);setup()
    tasks=[i for i,late in roster(host)];assert len(tasks)==24
    if len(sys.argv)>2:tasks=[tasks[0]]
    with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:rows=list(pool.map(one,tasks))
    Path('audit108'+str(host)+('_test' if len(tasks)<24 else '')+'.json').write_text(json.dumps(rows,allow_nan=False,default=lambda v:v.item()))
    print('verified',len(rows),sum(v['success'] for v in rows),flush=True)
