from run79 import Shift79,trace,encode,choose,jobs
from pathlib import Path
import sys,json,numpy as np,hashlib,time
from observe81 import cols
class Shift81(Shift79):
    def __init__(self,case,profile='base'):
        self.profile81=profile
        super().__init__(case,'tags')
def one(case,profile,out):
    start=time.monotonic()
    env=Shift81(case,profile)
    folder=Path(out);folder.mkdir(exist_ok=True,parents=True)
    path=folder/(case+'_'+profile+'.json')
    assert not path.exists()
    try:
        a=trace(env,lambda o:choose(o,'keep'),42)
        r=env.report73(a)
        e=env.e;meter=e.audit81;lines=a.pop('log')
        a.update(score=r,changes=meter.trace81,lower=meter.lower,profile=profile,world=env.world79,legacy=meter.legacy,events=meter.trace,kg=meter.kg,
          hashes_digest=hashlib.sha256(''.join(z[1] for z in lines).encode()).hexdigest(),
          sight={k:dict(lock=v.lock,log=v.log) for k,v in env.optic.sights.items()},heavy=e.heavy70,light=e.light_clear,contact=e.contact70,
          approaches=e.approaches)
        records=np.array(meter.rows).reshape(-1,len(cols.split()))
        np.savez_compressed(path.with_suffix('.npz'),rows=records,cols=cols,hashes=[z[1] for z in lines],steps=np.array([s[:10] for s in env.steps]),phase=[s[10] for s in env.steps])
        with path.open('x') as f:json.dump(a,f,default=encode,allow_nan=False)
        print(case,profile,round(time.monotonic()-start,1),len(records),a['metrics']['failure'] or 'complete',a['metrics']['seconds'],a['metrics']['wh'],flush=True)
    finally:env.close()
if __name__=='__main__':one(*sys.argv[1:])
