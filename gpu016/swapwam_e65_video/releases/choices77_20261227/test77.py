"""Reset and physics checks plus score and causality regressions."""
import math,numpy as np,os
from options77 import Options,CHOICES
from objective71 import potential,Prices
from clock20 import Clock20
from cue77 import choose
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and len(set(CHOICES))==12
def invalid(f):
    try:f()
    except (ValueError,RuntimeError):return
    raise AssertionError("invalid action or premature audit accepted")
for rope,kg in [(12.,70.70),(16.3,92.44)]:
    e=Options(where='right',kg=kg,rope=rope)
    try:
        o,i=e.reset(seed=4298);x=e.plant.e;m=x._model
        assert e.observation_space.contains(o) and not i and o['instruments'][7]==0
        assert not set(o).intersection({'where','kg','swing','placed','ground_truth','controller'})
        assert abs(m.body_mass[x._bundle_body_id]-kg)<1e-6
        l=(rope-.04)/8
        for j in range(1,8):assert abs(m.body('sling_seg_'+str(j)).pos[2]+l)<1e-6
        assert abs(m.body('sling_hook').pos[2]+l)<1e-6
        for j in range(8):assert abs(m.geom('sling_seg_geom_'+str(j)).size[1]-l/2)<1e-6
        assert abs(o['rope_m'][0]-rope)<1e-5 and o['search_action']==0
        invalid(e.audit);o['mask'][13]=1
        invalid(lambda:e.step(13));invalid(lambda:e.step(25));invalid(lambda:e.step(-1))
        for _ in range(3):
            o,r,d,tr,i=e.step(0)
            assert not i and r<0 and not d and not tr and e.observation_space.contains(o)
        print('model, observations and step verified',rope,kg)
    finally:e.close()
def utility(done,failed,low,t,wh):
    return sum(potential(dict(orders=1,delivered=done,failure=failed,low=low,seconds=t,wh=wh,swaps=0),0,Prices(.5,.5,0.)).values())
assert utility(1,False,0,1e8,1e8)>utility(1,False,1,0,0)>utility(1,True,0,0,0)>utility(0,True,0,0,0)
assert utility(1,False,0,100,100)>utility(1,False,0,110,120)
history=[(i/10,i*.5,0,0,5) for i in range(61)]
assert Clock20().preview().status=='no_donor' and not Clock20(history).preview().available
a=Clock20(history,completed=True)
for i in range(50):assert a.observe(i/10,i*.4,0,0).status=='waiting'
assert a.observe(5.,20,0,0).available and a.preview(3.).status=='exhausted' and a.preview(1.).x==25
assert a.observe(6.,25,0,0).status=='clock_gap' and not a.preview().available
a.cancel();assert a.preview().status=='cancelled'
print('failure priority, reserve, matched workload and Clock20 verified')
