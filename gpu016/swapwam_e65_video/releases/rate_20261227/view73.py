"""Action-fixed camera check, with no stored footage. Summarize synchronized observations."""
from fair71 import choose
from shift73 import Shift73 as Probe
from pathlib import Path
from target import digest
import hashlib,json,sys,numpy as np
view=sys.argv[1]
env=Probe('R2736796899',orders=1,view=view)
rows=[];clocks=[];frames=[];old=0;last=None;g=hashlib.sha256()
try:
    o,_=env.reset(seed=4298)
    for i in range(1600):
        assert env.observation_space.contains(o)
        valid=int(o['frame_mask'].sum());x=o['rgb'];k=choose(o,'follow')
        t=float(o['clocks'][1])
        old=1 if last is None or abs(t-last-.25)>.025 else min(17,old+1)
        last=t;clocks.append(t)
        if view in ('off','no_render'):assert valid==0 and not x.any()
        else:
            assert valid==min(17,i+1) and x[-1].std()>1 and (valid==17 or not x[:-valid].any()),(i,valid,t,x[-1].std())
            frames.append(hashlib.sha256(x[-1].tobytes()).hexdigest())
            if view=='sequence':
                assert np.allclose(o['frame_age'][-valid:],t-np.array(clocks[-valid:]),atol=1e-5)
                assert [hashlib.sha256(a.tobytes()).hexdigest() for a in x[-valid:]]==frames[-valid:]
            else:assert not o['frame_age'].any()
            if view=='latest':assert (x[-valid:]==x[-1]).all()
        state=digest({j:v for j,v in o.items() if j not in ('frame_mask','rgb','frame_age')})
        now=hashlib.sha256(x[-1].tobytes()).hexdigest() if valid else ''
        seq=hashlib.sha256(x.tobytes()).hexdigest()
        rows.append([state,k,valid,now,seq,t,old])
        if i%100==0:print('progress',i,flush=True)
        o,_,done,tr,info=env.step(k)
        assert not tr and not info
        if done:break
    result=env.audit()
    assert result['metrics']['finished']
    Path('views',view+'.json').write_text(json.dumps(dict(rows=rows,metrics=result['metrics'],records=result['records']),default=lambda x:x.item(),allow_nan=False))
    print('DONE',view,len(rows),flush=True)
finally:env.close()

