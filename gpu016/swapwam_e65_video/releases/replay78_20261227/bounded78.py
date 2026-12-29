"""Post-hoc control. No positive speed correction above both existing speed references."""
import run78,sys
from guide78 import clip
from feedback78 import Follower
class Bounded(Follower):
    def __init__(self,donor,completed):
        super().__init__(donor,completed)
        self.orig=None
    def observe(self,t,pos,vel):
        super().observe(t,pos,vel)
        self.orig=None if self.ref is None else self.ref[0]-self.adjust[-1][2]
    def correct(self,target,nominal,cap,coefficient,rem):
        v=super().correct(target,nominal,cap,coefficient,rem)
        if self.orig is None or self.adjust[-1][2]<=0:return v
        w=min(clip(self.since/1.5,0.,1.),clip((rem-55.)/30.,0.,1.))
        limit=(1.-w)*nominal+w*max(nominal,clip(self.orig,4.,cap)*coefficient)
        return min(v,limit)
def make(arm,donor,completed):
    assert arm=='bounded'
    return Bounded(donor,completed)
if __name__=='__main__':
    run78.Guide=make
    run78.run(sys.argv[1],'bounded',float(sys.argv[2]))
