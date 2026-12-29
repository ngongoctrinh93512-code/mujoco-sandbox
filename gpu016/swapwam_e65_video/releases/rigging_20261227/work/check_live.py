"""Small isolated rule tests. Read only observation in the rule. No learning or model writes."""
from shift69 import Shift69
from contract import compare,audit
from rules import act
import sys,json,numpy as np
from target import digest
def run(name,mode,orders,limit,event,known):
    env=Shift69(name,orders=orders,limit=limit,view=mode,event_order=event,known=known)
    try:
        obs,info=env.reset(seed=42)
        assert not info
        start=digest(obs);trace=[];score=0.
        for i in range(10000):
            assert env.observation_space.contains(obs)
            trace.append(digest({k:v for k,v in obs.items() if k not in ('rgb','frame_mask')}))
            if i==16:
                fm=obs['frame_mask'].astype(bool)
                if mode=='sequence':assert fm.all() and np.any(obs['rgb'][0]!=obs['rgb'][-1])
                elif mode=='latest':assert fm.all() and np.all(obs['rgb']==obs['rgb'][-1])
                else:assert not fm.any() and not obs['rgb'].any()
            action=act(obs,'fixed')
            obs,r,done,cut,info=env.step(action)
            score+=r
            assert not info and not cut and np.isfinite(score)
            if done:break
        assert done and not obs['mask'].any()
        a=env.audit();assert start==a['initial_hash'] and abs(score-sum(audit(a).values()))<1.e-7
        m=a['metrics'];assert m['finished']==(limit>5.)
        print('PASS',mode,name,orders,event,round(score,5),m['failure'] or 'done',m['swaps'],flush=True)
        if '--save' in sys.argv:
            from pathlib import Path
            out=Path('report_'+name+'_'+mode+'_'+str(event)+'.json')
            assert not out.exists()
            out.write_text(json.dumps(a,default=lambda x:x.item()))
        return trace,a
    finally:env.close()
if __name__=='__main__':
    if sys.argv[1]=='smoke':
        samples=[run('R7875193180',mode,1,5.,0,False) for mode in ('sequence','latest','off','no_render')]
        assert all(x[0]==samples[0][0] for x in samples)
        print('PASS vision ablation, matched dynamics')
    else:
        arm=sys.argv[1]
        run('R7875193180' if arm=='short' else 'R4511853386','no_render',4,250.,4,True)

