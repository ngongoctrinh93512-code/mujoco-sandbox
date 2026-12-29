"""Standalone interface and invariants. Never connect to a vehicle."""
from choice78 import Choice78
from guide78 import Guide
from feedback78 import Follower
import os,json,numpy as np
from pathlib import Path
assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']==''
h=json.loads(Path('history/R3389476488.json').read_text())
for history,done in ((None,True),(h,False),([],True),([[0,0,0,0,0],[.8,20,0,0,1]],True)):
    g=Guide('sync',history,done)
    for i in range(61):g.observe(i/10,[-i/2,0,0],[0,0,0])
    assert not g.refs
    pt=[1.,1.,1.]
    assert g.correct(pt,7.,10.,1.,250.)==7. and pt==[1.,1.,1.]
g=Follower(h,True)
for i in range(101):
    g.observe(i/10,[-i/4,0,0],[-2.5,0,0])
    if i<80:assert g.ref is None
assert g.gate==8. and g.adjust
for y,alt in [(-120.,0.),(200.,400.)]:
    pt=[0.,y,alt];v=g.correct(pt,6.,9.,1.,200.)
    assert 4<=v<=9 and 0<=pt[2]-alt<=6 and abs(pt[1]-y)<=4
    pt=[0.,y,alt];assert g.correct(pt,6.,9.,1.,30.)==6 and pt==[0.,y,alt]
g.observe(10.8,[-32,0,0],[-3,0,0]);assert g.ref is None
g.cancel();assert g.ref is None and g.cancelled
e=Choice78('R3389476488',history=h,completed=True,kg=81.47)
try:
    o,info=e.reset(seed=42)
    assert not info and e.observation_space.contains(o)
    assert not o['guide'].any() and not o['load_motion'].any() and o['instruments'][7]==0.
    for k in range(4):
        o,r,d,tr,i=e.step(0)
        assert not d and not tr and r<0 and e.observation_space.contains(o) and not i
    print('choice, delay, arrival, saturation and missing-data checks passed')
finally:e.close()
