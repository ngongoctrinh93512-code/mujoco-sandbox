"""10 Hz gate-response model. Independent of target telemetry at inference."""
import math,json
import numpy as np
from pathlib import Path
from fertilizer.auger_feed import AugerFeedDynamics
from fertilizer.spread_env import FertilizerSpreadMuJoCoEnv

class GateFeed(AugerFeedDynamics):
    """Empirical gate envelope for speed-linked rates. The tail uses last delivered flow."""
    def __init__(self,cfg,profile):
        super().__init__(cfg)
        self.keep_legacy_fall=False
        self.rise=np.asarray(profile['rise'],float)
        self.fall=np.asarray(profile['fall'],float)
        for z in [self.rise,self.fall]:
            if len(z)!=20 or not np.all((z>=0)&(z<=1)): raise ValueError('invalid profile')
        if (np.diff(self.rise)<0).any() or (np.diff(self.fall)>0).any(): raise ValueError('nonmonotone')
        self.reset()
    def reset(self,init_mass_kg=None):
        super().reset(init_mass_kg)
        self.opened=False
        self.age=20
        self.anchor=0.
    def step(self,dt_s,target_rate_kg_s,target_disc_rpm):
        if not math.isclose(dt_s,.1,abs_tol=1e-9) or not np.isfinite([target_rate_kg_s,target_disc_rpm]).all():
            raise ValueError('finite inputs at 10 Hz required')
        c=self.cfg
        cmd=max(0.,min(c.max_rate_kg_s,float(target_rate_kg_s)))
        gate=cmd>0
        if gate!=self.opened:
            self.anchor=self.flow_kg_s
            self.age=0
            self.opened=gate
        if gate:
            w=self.rise[self.age] if self.age<20 else 1.
            q=w*cmd+(1-w)*self.anchor
        else:
            if self.keep_legacy_fall:
                return super().step(dt_s,0.,target_disc_rpm)
            q=self.anchor*self.fall[self.age] if self.age<20 else 0.
        self.age+=1
        rpm=min(c.max_disc_rpm,max(0.,target_disc_rpm))
        self.disc_rpm=rpm+(self.disc_rpm-rpm)*math.exp(-dt_s/max(.05,c.tau_disc_s))
        dm=min(self.remain_kg,dt_s*q)
        self.remain_kg-=dm
        self.discharged_total_kg+=dm
        self.flow_kg_s=dm/dt_s
        self.auger_rpm=self.flow_kg_s/max(1e-6,c.k_mass_per_auger_rpm)
        if abs(self.remain_kg+self.discharged_total_kg-c.init_mass_kg)>1e-8: raise ArithmeticError('mass')
        return dict(discharged_kg=dm,flow_kg_s=self.flow_kg_s,remain_kg=self.remain_kg,
                    disc_rpm=self.disc_rpm,auger_rpm=self.auger_rpm,starved=float(dm<dt_s*q))
class SpreadV2(FertilizerSpreadMuJoCoEnv):
    def __init__(self,*args,profile=None,**kwargs):
        super().__init__(*args,**kwargs)
        if self.control_hz!=10: raise ValueError('10 Hz only')
        if self.airframe not in ('T100S','T70P'): raise ValueError('v2 limited to T100S/T70P')
        if profile is None:
            profile=json.loads(Path(__file__).with_name('out').joinpath('profiles.json').read_text())[self.airframe]
        self.feed=GateFeed(self.feed_cfg,profile)
        self.feed.keep_legacy_fall=(self.airframe=='T70P')
