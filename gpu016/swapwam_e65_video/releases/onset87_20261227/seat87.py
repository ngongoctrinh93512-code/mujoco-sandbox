"""Experimental single-leg tension feedback. No simulator contact or geometry read."""
import math
class Settle:
    def __init__(self):
        self.last=None;self.began=None;self.low=None;self.trim=0.;self.ready=False;self.log=[]
    def step(self,t,elapsed,vz,tension,kg):
        n=int((t+1e-7)*10)
        if n==self.last:return self.trim
        cont=self.last is not None and n==self.last+1
        self.last=n
        stable=elapsed>=4 and abs(vz)<.12 and 0<=tension and kg>0 and all(math.isfinite(z) for z in (t,elapsed,vz,tension,kg))
        self.began=(self.began if cont and self.began is not None else n) if stable else None
        self.low=(self.low if cont and self.low is not None else n) if stable and tension<32 else None
        if stable and n-self.began>=8 and 24<tension<.90*kg:
            self.trim=min(.35,self.trim+.015)
        self.ready=bool(self.trim and self.low is not None and n-self.low>=20)
        self.log.append([n,elapsed,vz,tension,kg,self.trim,self.ready])
        return self.trim
def patch(s):
    a='                z_touch = pad_A_gz + self._uav_to_bundle_dz + 0.12'
    b="                    if tag=='halt' and self._phase_t<20.:"
    assert s.count(a)==1 and s.count(b)==1
    s=s.replace(a,a+"""
                if not hasattr(self,'seat87'):
                    from seat87 import Settle
                    self.seat87=Settle()
                z_touch-=self.seat87.step(self._t_s,self._phase_t,float(uav_vel[2]),self._last_tension_N/9.81,self._m_payload_kg)""")
    return s.replace(b,"""                    if tag in ('wait','halt') and self.seat87.ready and self._phase_t<20. and abs(uav_vel[2])<.12 and 0<=self._last_tension_N/9.81<32.:
                        gate.changes.append([self._t_s,'sustained_low',pad_bundle_agl,uav_vel[2],self._last_tension_N/9.81])
                        tag='standard'
"""+b)
def test():
    for kg in (80.,100.):
        for tension in (kg,kg*.95,float('nan'),-1.,0.):
            s=Settle()
            for j in range(200):s.step(j/10,j/10,0,tension,kg)
            assert s.trim==0 and not s.ready
    s=Settle()
    for i in range(201):
        s.step(i/10,i/10,0.,61.,83.6)
        assert not s.ready
    assert s.trim==.35
    for j in range(20):s.step((201+j)/10,5.,0.,15.,83.6)
    assert not s.ready
    s.step(22.2,5.,0.,15.,83.6);assert not s.ready
    for j in range(20):s.step((223+j)/10,6.,0.,15.,83.6)
    assert s.ready
    s.step(24.3,6.,0.,32.,83.6);assert not s.ready
if __name__=='__main__':test()

