"""Matched system checks, with task lengths fixed in advance. No training."""
from mission import Mission
from rules import act,risk
import hashlib,json,sys
import numpy as np
from pathlib import Path
def run(rid,arm,output,seed=42):
    e=Mission(rid,orders=4,known=True,camera=False)
    out=Path(output);out.mkdir(exist_ok=True,parents=True)
    f=out/(rid+'_'+arm+'.json')
    if f.exists():raise FileExistsError(f)
    try:
        o,info=e.reset(seed=seed)
        init=e.book.cost();ret=0.;g=hashlib.sha256();events=[];cuts=[];d=0;requested=None
        for i in range(10000):
            assert not info and not o['frame_mask'].any() and not o['rgb'].any()
            for k in sorted(o):
                if k!='rgb':g.update(np.asarray(o[k]).tobytes())
            if o['mask'][8] or o['mask'][12]:
                assert len(e.points)==d+1
                d+=1
                h=o['history']
                assert h[:,0].sum()==d and np.allclose(h[-d:,1],e._loads[:d])
                events.append(dict(hash=g.hexdigest(),soc=float(o['instruments'][6]),history=h.tolist(),fixed=risk(o,'fixed'),adaptive=risk(o,'adaptive'),action=act(o,arm),time=float(o['clocks'][0])))
            a=act(o,arm)
            assert o['mask'][a] and e.observation_space.contains(o)
            if a in (10,11):
                assert requested is None
                requested=float(o['clocks'][0])
            o,r,done,tr,info=e.step(a);ret+=r;assert not tr
            if o['clocks'][2]>len(cuts):
                assert not done and requested is not None and len(e.landings)==len(cuts)+1
                assert o['clocks'][0]-requested>e.swap_seconds and o['clocks'][2]==len(cuts)+1
                requested=None
                assert o['clocks'][1]==0. and o['instruments'][6]==100. and o['history'][:,0].sum()==d
                cuts.append(i)
            if i%500==0:print(rid,arm,i,d,flush=True)
            if done:break
        else:raise AssertionError('unfinished')
        assert not o['mask'].any() and abs(ret+info['cost']-init)<1.e-7
        assert len(cuts)==info['swaps'] and len(e.landings)==len(cuts)+int(info['finished'])
        if info['finished']:assert d==4 and np.isclose(sum(e._loads),info['kg'])
        result=dict(case=rid,arm=arm,seed=seed,load=e._loads,events=events,metrics=info,landings=e.landings,receipts=e.receipts,total=ret)
        f.write_text(json.dumps(result,indent=2,default=lambda a:a.item()))
        print('END',rid,arm,info,flush=True)
    finally:e.close()
if __name__=='__main__':run(*sys.argv[1:])

