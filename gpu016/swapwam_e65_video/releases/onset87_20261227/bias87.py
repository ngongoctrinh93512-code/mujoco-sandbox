"""Estimate supported weight from the tension signal. Only change feed-forward, never simulated mass."""
from seat87 import Settle
class Bias(Settle):
    def __init__(self):
        super().__init__();self.support=0.
    def step(self,t,elapsed,vz,tension,kg):
        old=self.last
        super().step(t,elapsed,vz,tension,kg)
        if self.last!=old:
            if self.trim and self.began is not None and self.last-self.began>=8:
                self.support=max(0.,self.support+max(-.025*kg,min(.025*kg,.18*(kg-tension-self.support))))
            elif self.support:self.support=max(0.,self.support-.025*kg)
            self.support=min(self.support,kg*.85)
            self.log[-1].append(self.support)
        return self.trim
def patch(s):
    changes=[
      ('from seat87 import Settle','from bias87 import Bias as Settle'),
      ('                z_touch-=self.seat87.step(self._t_s,self._phase_t,float(uav_vel[2]),self._last_tension_N/9.81,self._m_payload_kg)','''                z_touch-=self.seat87.step(self._t_s,self._phase_t,float(uav_vel[2]),self._last_tension_N/9.81,self._m_payload_kg)
                self._m_eff=self._m_loaded_kg-self.seat87.support'''),
      ('self._m_eff_release_start = self._m_loaded_kg','self._m_eff_release_start = self._m_eff'),
      ('self._m_eff = self._m_eff_release_start - ramp_dn * self._m_payload_kg','self._m_eff = self._m_eff_release_start - ramp_dn * (self._m_payload_kg - self.seat87.support)')]
    for a,b in changes:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s

