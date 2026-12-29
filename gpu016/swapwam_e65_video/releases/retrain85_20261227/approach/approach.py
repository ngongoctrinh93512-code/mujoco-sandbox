"""Only the caller supplies the old endpoint and prefix. No future gates or model outcomes."""
from math import isfinite
def assess(old_height20,z,distance,closing,old_time,donor_time,down=4.):
    if not all(isfinite(t) for t in (old_height20,z,distance,closing,old_time,donor_time,down)) or closing<=0 or down<=0 or distance<=20:return None
    travel=(distance-20)/closing
    descent=max(z-old_height20,0.)/down
    return dict(coast=travel,descent=descent,combined=max(travel,descent),old=old_time,heavy=donor_time,
                old_combined=max(old_time,descent),pressure=descent-travel)
class Approach:
    """One 10-Hz stream. EN plane relative to launch, old axis pointing from A to B."""
    def __init__(self,A,u,old_height20,old_times,heavy_times):
        self.A=A;self.u=u;self.target=old_height20
        self.times=old_times;self.other=heavy_times
        self.height=[];self.dist=[];self.gates={};self.started=False
    def step(self,x,y,z,loaded_motion):
        d=(x-self.A[0])*self.u[0]+(y-self.A[1])*self.u[1]
        i=len(self.dist);self.dist.append(d);self.height.append(z)
        if loaded_motion:self.started=True
        if not self.started or i<10:return ()
        obs=[]
        for r in [140,100,80,60,40,20]:
            if r in self.gates or d>r:continue
            closing=self.dist[i-10]-d
            self.gates[r]=dict(i=i,current_z=z,d=d,closing=closing)
            if r!=20:
                p=assess(self.target,z,d,closing,self.times[r],self.other[r])
                if p:
                    self.gates[r].update(p)
                    if i>=30:
                        recent=(self.height[i-30]-z)/3
                        alt=assess(self.target,z,d,closing,self.times[r],self.other[r],recent)
                        if alt:self.gates[r].update(recent_down=recent,recent_combo=alt['combined'])
            obs.append((r,self.gates[r]))
        return tuple(obs)

