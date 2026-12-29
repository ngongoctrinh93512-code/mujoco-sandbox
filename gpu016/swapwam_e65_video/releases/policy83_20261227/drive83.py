from pathlib import Path
import sys,os,hashlib,json,time
from pilot83 import Pilot
from bridge81 import Visual81
from target import digest
from run79 import encode
def one(i,arm,policy,out):
    start=time.monotonic();p=Pilot(policy)
    path=Path(out)/(i+'_'+arm+'.json');path.parent.mkdir(exist_ok=True,parents=True)
    assert not path.exists()
    h=Visual81(i,'base');log=[];track=[];ret=0.
    try:
        o,info=h.reset(seed=42)
        for j in range(1800):
            assert not info and h.observation_space.contains(o)
            n=len(p.events);cmd=p.step(o)
            if n!=len(p.events):p.events[n].update(step=j,prior=ret)
            assert o['mask'][cmd] and o['instruments'][7]==o['load_sensor'][1]
            log.append([j,digest(o),cmd,float(o['instruments'][6])])
            if j%4==0:track.append([round(float(t),4) for t in [o['clocks'][1],*o['instruments'][:8],o['phase']]])
            o,r,d,tr,info=h.step(cmd);ret+=r
            assert not tr and not info
            if d:break
        assert d
        a=h.env.audit();a['log']=log;b=h.env.report73(a)
        assert abs(ret-b['undiscounted_return'])<1e-7
        m=a['metrics']
        if m['finished']:assert len(p.events)==2
        a.update(case=i,arm=arm,score=b,decisions=p.events,track=track)
        tmp=path.with_suffix('.partial')
        tmp.write_text(json.dumps(a,default=encode,allow_nan=False));tmp.rename(path)
        print('closed',i,arm,round(time.monotonic()-start,2),round(ret,5),m['failure'] or 'ok',[(e['a'],round(e['progress'],3),e['z'][-1]) for e in p.events],flush=True)
    finally:h.close()
if __name__=='__main__':
    i,arm,ps,out=sys.argv[1:]
    pol=json.loads(Path(ps).read_text()) if ps.endswith('.json') else [int(c) for c in ps]
    one(i,arm,pol,out)
