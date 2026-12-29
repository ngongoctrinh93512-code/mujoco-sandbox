"""Reproduce fixed controls in a fresh closed-loop run. Assert no camera effect at every step."""
from pathlib import Path
from camera94 import Live94,split,N
from target import digest
from pilot83 import Pilot
from run79 import encode
from collections import deque
import numpy as np,hashlib,json,sys,time
def do(i,folder='clips94'):
    dest=Path(folder);dest.mkdir(exist_ok=True)
    out=dest/(i+'.json');assert not out.exists()
    p=Path('combined91runs')/(i+'_joint.json')
    ref=json.loads(p.read_bytes());h=Live94(i);pilot=Pilot([0,0]);started=time.monotonic()
    times=[];frames=[];meters=[];events=[];labels=[];seen=deque(maxlen=N);hashes=[]
    try:
        o,info=h.reset(seed=42)
        for j in range(1800):
            assert not info and h.observation_space.contains(o)
            u={k:v for k,v in o.items() if not k.startswith('live_')}
            assert digest(u)==ref['log'][j][1],(i,j)
            n=len(pilot.events);action=pilot.step(u)
            assert action==ref['log'][j][2]
            if o['phase']==6:
                t=float(o['clocks'][1]);img=o['live_rgb'][-1].copy()
                mask=o['live_mask'].astype(bool)
                if seen and t-seen[-1][0]>.2501:seen.clear()
                seen.append((t,img))
                assert mask.sum()==len(seen) and mask[-1] and o['live_age'][-1]==0
                assert np.allclose(o['live_age'][mask],[t-s for s,a in seen],atol=1.e-5)
                assert np.array_equal(o['live_rgb'][mask],np.array([a for s,a in seen]))
                if n!=len(pilot.events):
                    still=split(o,'still');off=split(o,'meter')
                    assert not off['live_rgb'].any() and np.all(still['live_rgb'][mask]==img)
                    events.append([len(times),j,t,len(seen)])
                times.append(t);frames.append(img);hashes.append(hashlib.sha256(img.tobytes()).hexdigest())
                meters.append(o['instruments'].copy())
                # Ground truth for held-out evaluation only. This value is never sent to the actor.
                labels.append(h.env.env.e._last_swing_deg)
            else:
                seen.clear();assert not o['live_mask'].any()
            o,r,d,tr,info=h.step(action)
            assert not tr and not info
            if d:break
        assert d and j+1==len(ref['log'])
        a=h.env.env.audit();assert a['metrics']==ref['metrics']
        if times:
            x=np.asarray(frames,np.uint8)
            assert len(set(hashes))>1 and len(events)==2
            np.savez_compressed(dest/(i+'.npz'),rgb=x,t=np.asarray(times),instruments=np.asarray(meters))
            np.savez_compressed(dest/(i+'_judge.npz'),swing=np.asarray(labels))
            np.save(dest/(i+'_preview.npy'),x[[e[0] for e in events]])
        else:assert not a['metrics']['finished']
        report=dict(case=i,source=hashlib.sha256(p.read_bytes()).hexdigest(),events=events,times=times,hashes=hashes,steps=j+1,metrics=a['metrics'])
        out.write_text(json.dumps(report,default=encode,allow_nan=False));print('reproduced',i,len(times),len(set(hashes)),events,round(time.monotonic()-started,1),flush=True)
    finally:h.close()
if __name__=='__main__':do(*sys.argv[1:])
