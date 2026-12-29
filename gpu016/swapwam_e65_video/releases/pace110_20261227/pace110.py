from pathlib import Path
import os,sys,json,shutil,numpy as np,subprocess
from concurrent.futures import ThreadPoolExecutor
from joint91 import roster
from audit93 import extract
from fit83 import check,read
P=Path('pace110_double')
def setup():
    if P.exists():
        assert (P/'pace110.py').read_bytes()==Path(__file__).read_bytes()
        return
    shutil.copytree('soft108_double',P,symlinks=True)
    f=P/'plant.py';assert not f.is_symlink()
    s=f.read_text()
    a="    scope={}"
    patch="""
    put('            _az_climb = 0.65 if self.calibrate_cable_dynamics else 4.0','''            if self._phase_t<8. and known and z_gap>1.2 and z_hist>self._terrain_guard:
                margin110=observed_range-max(h_in,float(self._config.sling_length_m)+6.5)
                if margin110>0.:
                    blend110=min(1.,margin110/1.5)*min(1.,(8.-self._phase_t)/2.)
                    pace110=min(v_cruise*spd_scale,self._phase_t)
                    if pace110>v_xy_ca:
                        start110=v_xy_ca
                        v_xy_ca+=blend110*(pace110-v_xy_ca)
                        if not hasattr(self,'edits110'):self.edits110=[]
                        if not self.edits110 or self._t_s-self.edits110[-1][0]>=.0999:
                            self.edits110.append([self._t_s,self._phase_t,margin110,z_gap,z_hist-self._terrain_guard,start110,v_xy_ca,v_cruise*spd_scale,self._sense.epoch])
            _az_climb = 0.65 if self.calibrate_cable_dynamics else 4.0''')
"""
    assert s.count(a)==1
    f.write_text(s.replace(a,patch+a))
    f=P/'verify91.py';assert not f.is_symlink()
    s=f.read_text();a='a.update(plane107='
    assert s.count(a)==1
    f.write_text(s.replace(a,"a.update(edits110=getattr(h.env.e,'edits110',[]),plane107="))
    shutil.copyfile(__file__,P/'pace110.py')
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
    tr110=x['edits110']
    if tr110:
        n=int(4*tr110[0][0]);assert x['log'][:n]==y['log'][:n]
        for t,sec,m,g,h,old,new,lim,k in tr110:
            assert 0<sec<8 and m>0 and g>1.2 and h>0 and ps[k][4] and old<new<=lim+1e-6
            assert abs(new-old-min(1.,m/1.5)*min(1.,(8.-sec)/2.)*(min(lim,sec)-old))<1e-6
    else:assert x['metrics']==y['metrics'] and x['log']==y['log']
    return prev,sum(a[2]>0 for a in tr)
def one(i):
    p=Path('runs110')/(i+'_pace.json')
    if not p.exists():subprocess.run([sys.executable,'-Bu',str(P/'verify91.py'),i,'pace','00','runs110'],check=True)
    x=read(p);y=read(Path('runs108')/(i+'_soft.json'))
    prev,n=verify(x,y)
    a=extract(p);a.update(rise=prev,blended=n)
    print('validated',i,y['metrics']['failure'],a['success'],a['failure'],round(prev,3),n,round(a['wh'],2),flush=True)
    return a
if __name__=='__main__':
    host=int(sys.argv[1]);setup()
    tasks=[i for i,late in roster(host)];assert len(tasks)==24
    if len(sys.argv)>2:tasks=[tasks[0]]
    with ThreadPoolExecutor(max_workers=int(os.environ.get('N_WORKERS','10'))) as pool:rows=list(pool.map(one,tasks))
    Path('audit110'+str(host)+('_test' if len(tasks)<24 else '')+'.json').write_text(json.dumps(rows,allow_nan=False,default=lambda v:v.item()))
    print('verified',len(rows),sum(v['success'] for v in rows),flush=True)
