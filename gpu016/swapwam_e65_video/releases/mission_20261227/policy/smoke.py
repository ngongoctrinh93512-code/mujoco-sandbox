"""CPU smoke: objective limits, restricted inputs, dual-camera chain and terminal handling."""
from mission import Mission, LINES, P, POOL
from objective import Account
import json,numpy as np
def rejects(fn):
    try:fn()
    except (ValueError,RuntimeError):return
    raise AssertionError('unexpected acceptance')
def contracts():
    assert __debug__ and len(LINES)==96
    for rid,line in LINES.items():
        j=json.loads((P/'scenario'/(rid+'.json')).read_text())
        assert set(j)=={'caps','params','hold'}
        assert set(json.loads((P/'static'/rid/'inputs.json').read_text()))=={'d_m','soc_start'}
        assert set(json.loads((P/'cases'/(rid+'.json')).read_text()))=={'height_profile','loaded_z','loaded_speed','light_xy','loaded_xy'}
        assert len(POOL[line])>=8 and all(5<=v<=93.4 for v in POOL[line])
    for n in range(1,9):
        costs=[]
        for f in ('','timeout'):
            for missing in range(n+1):
                for low in range(n+1):
                    cheap=Account(n,delivered=n-missing,low=low,failure=f)
                    costs.append(cheap.cost());cheap.use(1.e8,1.e8);costs.append(cheap.cost())
        assert min(np.diff(costs))>0
    rejects(lambda:Mission('R7875193180',orders=0))
    rejects(lambda:Mission('R7875193180',orders=9))
    rejects(lambda:Account(4).use(0.,-1.))
    print('PASS 96 scenarios and objective order for lengths 1 to 8',flush=True)
def run():
    contracts()
    for rid,known in [('R7875193180',False),('R4511853386',True)]:
        for video in [False,True]:
            e=Mission(rid,orders=4,known=known,camera=video,limit=4.25)
            try:
                o,info=e.reset(seed=42);init=e.book.cost();ret=0.;views=[]
                assert not info and not o['history'].any() and not o['memory'].any() and not o['clocks'].any()
                assert bool(o['home'][0])==(rid=='R7875193180') and bool(o['route'][:,:,0].any())==known
                rejects(lambda:e.step(9))
                for i in range(18):
                    assert e.observation_space.contains(o)
                    assert o['frame_mask'].sum()==(min(i+1,17) if video else 0)
                    assert bool(o['rgb'].any())==video and not o['instruments'][7] and not o['history'].any()
                    if i==16 and video:
                        for patch in (o['rgb'][:,:,:128],o['rgb'][:,:,128:]):
                            assert np.any(patch[-1]!=patch[-5]) and patch.std()>1.
                    views.append({k:v for k,v in o.items() if k not in ('frame_mask','rgb')})
                    o,r,term,tr,info=e.step(0);ret+=r
                    assert not tr
                    if term:break
                    assert not info
                assert i==16 and term and info['failure']=='timeout' and not o['mask'].any()
                assert abs(ret-init+info['cost'])<1.e-7 and ret<0.
                rejects(lambda:e.step(0))
                if video:
                    assert all(np.array_equal(a[k],b[k]) for a,b in zip(quiet,views) for k in a)
                else:quiet=views
                print('PASS',rid,known,video,'masked actions, 17 frames, nonvisual inputs and terminal',flush=True)
            finally:e.close()
if __name__=='__main__':run()
