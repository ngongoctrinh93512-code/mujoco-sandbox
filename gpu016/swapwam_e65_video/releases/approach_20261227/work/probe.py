from mission import Mission
from local_motion import Motion
import sys,json,hashlib,numpy as np
from pathlib import Path
rid,rise,lap,orders,dest=sys.argv[1:]
e=Mission(rid,orders=int(orders),known=True,camera=False)
dest=Path(dest);dest.mkdir(exist_ok=True)
f=dest/(rid+'_'+rise+'_'+lap+'.json')
assert not f.exists()
try:
    obs,_=e.reset(seed=42)
    z=e.e.local=Motion(int(lap),float(rise))
    init=e.book.cost();total=0.;g=hashlib.sha256();prev=0;prefix=[]
    for i in range(8000):
        for k in sorted(obs):
            if k!='rgb':g.update(np.asarray(obs[k]).tobytes())
        if obs['instruments'][8] and not prev:prefix.append(g.hexdigest())
        prev=int(obs['instruments'][8])
        a=12 if obs['mask'][12] else 8 if obs['mask'][8] else 0
        obs,r,done,cut,m=e.step(a);total+=r
        if i%240==0:print(i,e.e._phase,z.mode,round(z.high,2),flush=True)
        assert not cut and e.observation_space.contains(obs)
        if done:break
    assert done and abs(init-total-m['cost'])<1e-7 and len(e.receipts)==m['delivered']
    out=dict(case=rid,lap=lap,rise=rise,load=e._loads,metrics=m,receipts=e.receipts,records=e.records,prefix=prefix,log=z.log,high=z.high,offset=z.offset,peak=z.peak,air=z.air,mode=z.mode)
    f.write_text(json.dumps(out,indent=2,default=lambda x:x.item()))
    print(m,flush=True)
finally:e.close()
