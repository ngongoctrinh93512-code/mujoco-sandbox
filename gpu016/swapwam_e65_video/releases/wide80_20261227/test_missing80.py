"""Force one missing artificial marker, leave geometry and all physics unchanged."""
import sys
from camera79 import Camera
from run79 import Shift79,trace,choose
import json
missing=sys.argv[1]
assert missing in ('B','A')
original=Camera.sense
def occluded(self,e,pos,centers,enabled):
    return original(self,e,pos,centers,enabled.replace(missing,''))
Camera.sense=occluded
case='R2685526252'
env=Shift79(case,'tags')
try:
    a=trace(env,lambda o:choose(o,'keep'),42)
    score=env.report73(a)
    assert a['metrics']['failure']=='unconfirmed_'+missing
    assert not a['receipts'] and not a['landings'] and not a['metrics']['delivered'] and not a['metrics']['finished']
    assert [e[1] for e in a['records']]==(['launch'] if missing=='B' else ['launch','hook'])
    assert env.optic.sights[missing].log and env.optic.sights[missing].lock is None
    assert not any(l[4] for l in env.optic.sights[missing].log)
    assert score['undiscounted_return']<-4.
    print(json.dumps(dict(missing=missing,detector_frames=len(env.optic.sights[missing].log),steps=a['steps'],reason=a['metrics']['failure'],delivered=a['metrics']['delivered'],reward=score['undiscounted_return'],events=[e[1] for e in a['records']])),flush=True)
finally:
    env.close();Camera.sense=original
