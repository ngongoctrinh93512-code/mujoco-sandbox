"""Same 5B, state, recomputed action plan and safety code. Freeze only the camera at leg entry."""
import cmdp_guard as sim
from cmdp_policy3 import Controller as Base
import os,time
from concurrent.futures import ProcessPoolExecutor
class CameraAtEntry(Base):
    def __init__(self,site,mode,*rest):
        assert mode=='5B_entry'
        super().__init__(site,'5B_full',*rest)
        self.clips={leg:[0.] for leg in self.clips}
def trial(site):
    sim.Controller=CameraAtEntry
    if '5B_entry' not in sim.MODES:sim.MODES.append('5B_entry')
    return sim.execute((site,'5B_entry'))
if __name__=='__main__':
    with ProcessPoolExecutor(min(4,int(os.getenv('N_WORKERS','10')))) as pool:
        for name in pool.map(trial,sim.SITES):print(name,flush=True)
