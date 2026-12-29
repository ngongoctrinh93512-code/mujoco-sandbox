"""Optional add-on. Fix longitudinal tracking lag using only the matched template and current measured progress."""
from guide78 import Guide,clip
import math
class Follower(Guide):
    def __init__(self,donor,completed):
        super().__init__('sync',donor,completed)
        self.adjust=[]
    def observe(self,t,pos,vel):
        super().observe(t,pos,vel)
        if self.ref is None:return
        h=self.clock.preview(0.)
        if not h.available:self.ref=None;return
        x,y,z=self.obs[-1][1:4]
        error=math.hypot(h.x,h.y)-math.hypot(x,y)
        # Four second correction, constrained to the inherited adjustment range.
        dv=clip(error/4.,-2.,2.)
        self.adjust.append([self.obs[-1][0],error,dv])
        self.ref=(self.ref[0]+dv,*self.ref[1:])
        self.refs[-1][2]=self.ref[0]
