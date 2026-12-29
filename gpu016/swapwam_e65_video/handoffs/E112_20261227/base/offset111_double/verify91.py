from pathlib import Path
import sys,os,hashlib,json,time
from pilot83 import Pilot
from env84 import Visual84
from target import digest
from run79 import encode
def one(i,arm,policy,out):
    start=time.monotonic();p=Pilot(policy)
    path=Path(out)/(i+'_'+arm+'.json');path.parent.mkdir(exist_ok=True,parents=True)
    assert not path.exists()
    h=Visual84(i);log=[];track=[];ret=0.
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
        import numpy as np
        meter=h.env.e.audit81
        x=np.asarray(meter.rows,float).reshape(-1,30)
        assert np.isfinite(x).all()
        judge={'accepted':False,'changes':h.handoff_report(),'events':meter.trace}
        if m['finished']:
            assert [q[1] for q in a['records']]==['launch','hook','release','receipt','land']
            s=x[x[:,1]>=3]
            u=int(np.flatnonzero(s[:,24]==0)[0])
            assert u>151 and np.max(np.abs(np.diff(s[:,0])-.002))<1e-6
            b=s[u-151:u];q=s[(s[:,20]>0)&(s[:,24]==1)]
            touch=bool(len(q));v=abs(float(q[0,13])) if touch else None
            support=float(b[:,21].min()/9.81/meter.kg);tension=float(b[:,22].max()/9.81)
            accepted=touch and support>=.5 and tension<32 and all(b[:,20]>0)
            judge.update(accepted=bool(accepted),support=support,tension=tension,impact=v,peak=float(q[:,21].max()/9.81/meter.kg) if touch else None)
        a.update(guard111=getattr(h.env.e,'guard111',[]),edits110=getattr(h.env.e,'edits110',[]),plane107=h.env.e._sense.echo105.plane,rise106=getattr(h.env.e,'trace106',[]),pings105=h.env.e._sense.echo105.stats,guard103=getattr(h.env.e,'trace103',[]),light103=h.env.e.light_clear,approach103=h.env.e.contact70,seating=h.env.e.seat87.log if hasattr(h.env.e,'seat87') else [],soft=getattr(meter,'edits90',[]),slack=getattr(meter,'slack',0.),judge85=judge,world=h.env.world79,ref_A=h.env.za,heavy=h.env.e.heavy70)
        np.savez_compressed(path.with_suffix('.npz'),rows=x)
        tmp=path.with_suffix('.partial')
        tmp.write_text(json.dumps(a,default=encode,allow_nan=False));tmp.rename(path)
        print('closed',i,arm,round(time.monotonic()-start,2),round(ret,5),m['failure'] or 'ok',[(e['a'],round(e['progress'],3),e['z'][-1]) for e in p.events],flush=True)
    finally:h.close()
if __name__=='__main__':
    i,arm,ps,out=sys.argv[1:]
    pol=json.loads(Path(ps).read_text()) if ps.endswith('.json') else [int(c) for c in ps]
    one(i,arm,pol,out)
