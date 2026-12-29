"""Replay branch only. Let the skids bear more weight once supported. No relaxed pass criteria."""
import numpy as np
def patch(s):
    key='        prop_res = self._propulsion.step_actuators_and_power('
    assert s.count(key)==1
    return s.replace(key,'''        if active_phase=="LAND_A" and self._land_substage=="DESCEND_LAND":
            # Support must be sustained, close to the pad, nearly stationary and released.
            if self._dock_log is not None:
                _,radius,rate,ncontact,_,height=self._dock_log
                if ncontact>0 and radius<=1.5 and rate<=.25 and height<.55 and not self._is_loaded:
                    self.support+=dt
                else:self.support=0.
                if self.support>.25:
                    if self.first_trim is None:self.first_trim=(self._t_s,radius,rate,ncontact,height)
                    share=min(.35,(self.support-.25)*.7)
                    thrust_N=thrust_N*(1.-share)
                    self.max_share=max(self.max_share,share)
        prop_res = self._propulsion.step_actuators_and_power(''')

