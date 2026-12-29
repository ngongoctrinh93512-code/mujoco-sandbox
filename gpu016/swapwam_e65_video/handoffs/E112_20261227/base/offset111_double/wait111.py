from pathlib import Path
import os,sys,json,shutil,numpy as np,subprocess
from concurrent.futures import ThreadPoolExecutor
from joint91 import roster
from audit93 import extract
from fit83 import check,read
P=Path('offset111_double')
def setup():
    if P.exists():
        assert (P/'wait111.py').read_bytes()==Path(__file__).read_bytes()
        return
    shutil.copytree('pace110_double',P,symlinks=True)
    f=P/'plant.py';assert not f.is_symlink()
    s=f.read_text()
    a="    scope={}"
    assert s.count(a)==1
    patch="""    put('                z_hold = pad_A_gz + (h_in if self.near else max(h_in,self._config.sling_length_m+2.5))','''                z_hold = pad_A_gz + (h_in if self.near else max(h_in,self._config.sling_length_m+2.5))
                if not self.near and float(uav_err_xy@uav_err_xy)>=1.4**2 and self._ref_pos[2]>z_hold:
                    if not hasattr(self,'guard111'):self.guard111=[]
                    if not self.guard111 or self._t_s-self.guard111[-1][0]>=.0999:
                        self.guard111.append([self._t_s,float(np.linalg.norm(uav_err_xy)),self._ref_pos[2]-z_hold])
                    z_hold=float(self._ref_pos[2])''')
"""
    f.write_text(s.replace(a,patch+a))
    f=P/'verify91.py';assert not f.is_symlink()
    s=f.read_text();a='a.update(edits110=';assert s.count(a)==1
    f.write_text(s.replace(a,"a.update(guard111=getattr(h.env.e,'guard111',[]),edits110="))
    shutil.copyfile(__file__,P/'wait111.py')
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
    assert x['rise106']==y['rise106']
    assert x['edits110']==y['edits110'] and x['heavy']==y['heavy']
    return prev,sum(a[2]>0 for a in tr)
def one(i):
    p=Path('runs111')/(i+'_wait.json')
    if not p.exists():subprocess.run([sys.executable,'-Bu',str(P/'verify91.py'),i,'wait','00','runs111'],check=True)
    x=read(p);y=read(Path('runs110')/(i+'_pace.json'))
    prev,n=verify(x,y)
    a=extract(p);a.update(rise=prev,blended=n)
    if y['metrics']['finished']:
        u=np.load(p.with_suffix('.npz'))['rows'];v=np.load(Path('runs110')/(i+'_pace.npz'))['rows']
        j=int(np.flatnonzero(v[:,1]>=3)[0])
        assert np.array_equal(u[:j+1],v[:j+1]) and u[j,1]==3
        n=int(v[j,0]*4)
        assert x['log'][:n]==y['log'][:n]
        a['before_ticks']=j+1
        if x['metrics']['finished']:
            r=u[(u[:,24]==1)&(u[:,20]>0)&(u[:,1]>=3)][0]
            a.update(first_stage=int(r[1]),at_contact=float(r[0]-u[j,0]),wait_time=float(u[u[:,1]==4][0,0]-u[j,0]),cruise_contacts=int(sum((u[:,1]==2)&(u[:,20]>0))))
    print('validated',i,y['metrics']['failure'],a['success'],a['failure'],round(prev,3),n,round(a['wh'],2),flush=True)
    return a
if __name__=='__main__':
    host=int(sys.argv[1]);setup()
    tasks=[i for i,late in roster(host)];assert len(tasks)==24
    if len(sys.argv)>2:tasks=[tasks[0]]
    with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:rows=list(pool.map(one,tasks))
    Path('audit111'+str(host)+('_test' if len(tasks)<24 else '')+'.json').write_text(json.dumps(rows,allow_nan=False,default=lambda v:v.item()))
    print('verified',len(rows),sum(v['success'] for v in rows),flush=True)
