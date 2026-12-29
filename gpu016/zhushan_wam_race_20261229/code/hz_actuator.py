"""Actuate caller-supplied commands in the frozen v2.6 T100S simulator.

The caller owns the 1 Hz clock, speed/height envelope and safety policy. Call
apply AFTER the upstream controller at every policy tick, including between
decisions, because the baseline writes 13.7 m/s during empty cruise. On a
phase/leg change pass the NEW leg's nominal profile with dh=0 and its speed.
Do not pass previously shifted waypoints as the nominal input.

Offset is relative to the supplied profile, not measured AGL. The autopilot
still blends approaches, limits climbs, accounts for radar availability and
may track a different actual speed or altitude. No aircraft state, terrain,
clearance labels or future observations are used to choose a command.
"""
from math import isfinite


def apply(env, loaded, wps, hm, dh, v):
    """Return (applied profile offset in metres, applied speed request in m/s).

    hm is the nominal margin passed to set_live_params, BEFORE the controller's
    loaded +2 m. wps is the immutable nominal A-to-B coarse profile for this
    leg. Both directions retain exactly the same horizontal coordinates.
    """
    hm,dh,v=float(hm),float(dh),float(v)
    if not (isfinite(hm) and isfinite(dh) and isfinite(hm+dh) and isfinite(v)):
        raise ValueError('non-finite phase command')
    if not isinstance(loaded,(bool,int)) or loaded not in (0,1):
        raise ValueError('loaded must be a boolean or 0/1')
    if not len(wps):
        raise ValueError('empty nominal profile')
    # The public API clips the requested speed and h_out. Its returned
    # h_margin_m is h_in even on outbound flight, so read back both registers.
    env.set_live_params(h_margin_m=hm+dh,v_cruise_ms=v)
    actual_hm=float(env._h_out_active)
    actual_v=float(env._v_cruise_active)
    actual_dh=actual_hm-hm
    if not (isfinite(actual_hm) and isfinite(actual_v)):
        raise RuntimeError('non-finite actuator readback')
    if loaded and abs(float(env._h_in_active)-(actual_hm+2.))>1.e-7:
        raise RuntimeError('unexpected loaded margin on this backend')
    # A common z translation preserves the nominal envelope and smoothing.
    # The simulator queries the nearest nominal knot each tick. No edits to
    # the polyline tracker, lap plan, integrators or waypoint order are needed.
    env._custom_waypoints_xyz=[[x,y,float(z)+actual_dh] for x,y,z in wps]
    return actual_dh,actual_v


class Ramp:
    """Optional causal smoothstep between two supplied commands over duration_s.
    Create once per leg. Call target(t, dh, v) on a decision, then at(t) on
    every controller tick. A new target starts from the current interpolation.
    Time is simulation time, in seconds. This helper makes no policy choices.
    """
    def __init__(self, dh, v, duration_s=1.):
        self.duration=float(duration_s)
        if not isfinite(self.duration) or self.duration<=0:
            raise ValueError('duration_s must be positive')
        self.start=None
        self.u=self.goal=(float(dh),float(v))

    def at(self,t):
        if self.start is None:
            return self.goal
        p=(float(t)-self.start)/self.duration
        if p>=1:
            return self.goal
        if p<=0:
            return self.u
        a=p*p*(3.-2.*p)
        return (self.u[0]+a*(self.goal[0]-self.u[0]),
                self.u[1]+a*(self.goal[1]-self.u[1]))

    def target(self,t,dh,v):
        t=float(t)
        if not isfinite(t) or (self.start is not None and t<self.start):
            raise ValueError('invalid decision clock')
        self.u=self.at(t)
        self.start=t
        self.goal=(float(dh),float(v))
