"""Private simulator sensor. No outbound access to maps, prior frames or hidden labels."""
import numpy as np
from pathlib import Path
import json
from scipy.ndimage import map_coordinates
from sensor104 import Survey
class Echo:
    def __init__(self,i,home,seed,pad):
        self.pad=pad;self.plane=[]
        p=Path(__file__).resolve().parent.parent
        self.survey=Survey(p/'prior104'/(i+'.npz'))
        world=p/'world'/i
        terrain=np.load(world/'z_grid.npy',allow_pickle=False)
        meta=json.loads((world/'scene_meta.json').read_text())
        self.origin=np.array([meta['x_min'],meta['y_min']])
        u,v=home[:2]-self.origin
        y,x=np.indices(terrain.shape);w=np.clip((5.-np.hypot(x-u,y-v))/2.,0.,1.)
        self.field=((1-w)*terrain+w*home[2]).astype('<f4')
        self.rng=np.random.default_rng(105+int(seed))
        self.stats=[]
    def read(self,e,xy,h,slot):
        dz,n=self.survey.offset(xy[None,:],int(e._is_loaded))
        loc=xy-self.origin
        z0=map_coordinates(self.field,[[loc[1]],[loc[0]]],order=1,cval=np.nan)[0]
        dist=float(h-z0-dz[0])
        assert np.isfinite(dist)
        if e._is_loaded:
            r=float(np.linalg.norm(xy-self.pad))
            w=max(0.,min(1.,(8.-r)/5.))
            w=w*w*(3.-2.*w)
            here=float(h-e._ground_z(*xy)) if w else None
            raw=dist
            if w:dist=(1.-w)*raw+w*here
            self.plane.append([slot,r,w,raw,here,dist])
        oldok=e._last_radar_locked and e._last_radar_source_mode=='mmwave_f14_6' and 0.1<=e._last_radar_obs_m<=59.3
        noise=self.rng.normal(0.,.15)
        if oldok:noise=e._last_radar_obs_m-e._last_uav_agl_radar_surface_m
        val=float(np.clip(dist+noise,0.,59.3)) if .1<=dist<=58.8 else 0.
        valid=val>=.1
        self.stats.append([slot,int(e._is_loaded),int(n[0]),int(oldok),int(valid),round(dist,5),round(val,5)])
        return val if valid else None
