"""Counterfactual redistribution at constant nominal flow budget. Uses only forward geometry."""
import missions as m
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
Base=m.EdgeRPM
class Smooth(Base):
    def act(self,obs):
        a=super().act(obs)
        if obs['seg_kind']!='pass':return a
        d=obs['pred_dist_to_bund_m'] if obs['pred_in_crop'] else 0.
        # Ramp gently towards boundaries to avoid switching the gate itself.
        proximity=np.clip((7.-d)/5.,0.,1.)
        a[2]*=(1.+boost-cut*proximity)
        return a
def run(job):
    global boost,cut
    backend,seed,wind,direction,boost,cut,low=job
    m.EdgeRPM=Smooth
    r=m.run((backend,str(low),seed,wind,direction))
    r.update(boost=boost,cut=cut,low=low)
    return r
if __name__=='__main__':
    import sys
    backend=sys.argv[1]
    if backend=='reduced':
        tasks=[(backend,501+i,1.5,0.,0.,.35,low) for i,low in enumerate([650,800,950,1102])]
    else:
        tasks=[(backend,seed,w,a,float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4])) for seed,w,a in [(41,0.,0.),(42,1.5,0.),(43,3.,90.),(44,2.,180.),(45,2.5,270.)]]
    with ProcessPoolExecutor(m.N_WORKERS) as pool:
        frame=pd.DataFrame(pool.map(run,tasks))
    frame.to_csv(m.OUT/f'refine_{backend}_{tasks[0][-1]}.csv',index=False)
    print(frame['boost cut low complete kg crop_mass_kg bund_mass_kg outside_mass_kg below_half_pct over_150_pct dosage_rmse_kg_per_mu union_cover duration'.split()].to_string(),flush=True)
