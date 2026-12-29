from bridge80 import Visual80
from sensor81 import LoadStream
from gymnasium import spaces
import numpy as np
class Visual81(Visual80):
    """A 10 Hz tension proxy plus camera. Keep the engine's release/receipt ledger separate."""
    def __init__(self,case,profile='base',*,kg=None):
        if profile not in ('base','pace','unload','guard84'):raise ValueError('profile')
        super().__init__(case,kg=kg)
        self.env.profile81=profile
        self.observation_space.spaces['load_sensor']=spaces.Box(0.,np.inf,(8,),np.float32)
    def reset(self,*,seed=None,options=None):
        self.live=LoadStream();self.pointer=0;self.last_slot=0
        return super().reset(seed=seed,options=options)
    def convert(self,o):
        obs=super().convert(o)
        for s in self.env.steps[self.pointer:]:
            t,x,y,z,_,_,vz,_,_,tension=s[:10]
            if t>float(o['clocks'][1])+2.e-5:raise ValueError('future telemetry')
            # do not duplicate a terminal sample or upsample a short event interval
            slot=int((t+1e-7)*10)
            if slot<=self.last_slot:continue
            self.last_slot=slot
            self.live.packet(round(t,4),x,y,z-self.env.za,vz,tension/9.81)
        self.pointer=len(self.env.steps)
        v=obs['load_sensor']=self.live.features(float(o['clocks'][1]))
        obs['instruments']=obs['instruments'].copy()
        obs['instruments'][7]=v[1]
        obs['instruments'][8]=v[3]
        return obs
