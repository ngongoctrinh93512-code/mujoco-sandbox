import csv,sys,os,hashlib,json,time
from pathlib import Path
import numpy as np
from shift73 import Shift73
from benchmark70 import trace
from fair71 import choose
D=Path(__file__).resolve().parent
jobs={r['case']:r for r in csv.DictReader(open(D/'jobs.csv'))}
homes={r['rid']:r for r in csv.DictReader(open(D/'home.csv'))}
assert len(jobs)==48 and set(homes)==set(jobs)
class Shift79(Shift73):
    def __init__(self,case,arm,kg=None):
        assert arm in ('prior','tags','blank')
        super().__init__(case,orders=1,view='no_render')
        self.capture=True
        self.arm79=arm
        self.xy79=[float(homes[case][k]) for k in ('x','y')]
        self.ground79=float(homes[case]['ground_a'])
        self.soc79=float(jobs[case]['soc'])
        self.k79=float(jobs[case]['kg'] if kg is None else kg)
    def _planned_loads(self):return [self.k79]
    def reset(self,**kw):
        o,i=super().reset(**kw)
        self.match.update(physics='E79-history',workload='retrospective mass',camera_mode='no_render')
        return o,i
    def close(self):
        if hasattr(self,'optic'):self.optic.cam.close()
        super().close()
def encode(x):
    if isinstance(x,(np.ndarray,np.generic)):return x.tolist()
    raise TypeError(str(type(x)))
def one(case,arm,out,kg=None):
    t=time.time()
    d=Path(out);d.mkdir(parents=True,exist_ok=True)
    stem=case+'_'+arm
    path=d/(stem+'.json')
    assert not path.exists()
    env=Shift79(case,arm,kg)
    try:
        a=trace(env,lambda o:choose(o,'keep'),42)
        e=env.e
        a.update(score=env.report73(a),arm=arm,world=env.world79,nav=[[0.,0.,env.za],[env.d,0.,env.za+env.dh]],start=env.home,
            init=env.optic.init,approaches=e.approaches,light=e.light_clear,contact=e.contact70,heavy=e.heavy70,
            sight={k:dict(lock=v.lock,log=v.log) for k,v in env.optic.sights.items()},last=env.steps[-1])
        a['hashes']=[r[1] for r in a.pop('log')]
        np.savez_compressed(d/(stem+'.npz'),state=np.array([v[:10] for v in env.steps]),phase=[v[10] for v in env.steps],**{k:np.array(v.rgb) for k,v in env.optic.sights.items()})
        with path.open('x') as f:json.dump(a,f,default=encode,allow_nan=False)
        print(stem,round(time.time()-t,1),a['metrics'],a['init'],[v.lock for v in env.optic.sights.values()],flush=True)
    finally:env.close()
if __name__=='__main__':one(*sys.argv[1:])
