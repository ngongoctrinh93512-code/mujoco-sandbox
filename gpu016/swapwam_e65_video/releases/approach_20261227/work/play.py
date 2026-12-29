"""Compare public 4-order E66 checks and E68 stress. In this file only, use privileged data to audit."""
from target import Task,digest
from rules import act
from faircheck import pair,verify
from pathlib import Path
import sys,json,numpy as np,hashlib
def run(rid,arm,event,dest,orders=4,known=True,seed=42):
    folder=Path(dest);folder.mkdir(exist_ok=True)
    f=folder/(rid+'_'+str(event)+'_'+arm+'.json')
    assert not f.exists()
    env=Task(rid,orders=orders,known=known,view='no_render',event_order=event)
    try:
        obs,_=env.reset(seed=seed)
        log=[];g=hashlib.sha256()
        for i in range(10000):
            g.update(digest(obs).encode())
            a=act(obs,arm)
            if obs['mask'][8] or obs['mask'][12]:
                log.append((i,g.hexdigest(),a,float(obs['instruments'][6])))
            obs,r,done,tr,info=env.step(a)
            if i%500==0:print(rid,arm,event,i,flush=True)
            assert not tr and env.observation_space.contains(obs)
            if done:break
        assert done
        a=env.audit();a.update(log=log,arm=arm)
        verify(a)
        assert pair(a,a)['status'] in ('tie','reserve_review','both_failed')
        f.write_text(json.dumps(a,default=lambda v:v.item()))
        print('END',rid,arm,event,info,flush=True)
    finally:env.close()
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4])

