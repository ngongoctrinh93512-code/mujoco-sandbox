"""Retrospective partial identification, never used by the predictor.
Optimistically permit arbitrary acceleration and zero handling time.
Only applies to repetition of the specified route under the specified envelope.
"""
import numpy as np,pandas as pd, json
from scipy.optimize import linprog
from pathlib import Path
from src.terrain import TerrainQuery
from .batch import V3,ROOT,SITE

def bound(p,tq,canopy=0.,limit=30.,up=3.,down=3.,horizontal=13.8):
    z=tq.get_elevation(*p.T)
    ds=np.linalg.norm(np.diff(p,axis=0),axis=1)
    dist=np.r_[0,np.cumsum(ds)]
    # Hypothetical surface offsets above ground, smoothly zero at the two terminals.
    offset=canopy*np.minimum(1.,np.minimum(dist,dist[-1]-dist)/40.)
    levels=z+offset
    n=len(z)
    # Fixed endpoint levels 14 m allow the sling to approach each ground pad.
    lo=levels+17.5;hi=levels+limit
    lo[[0,-1]]=hi[[0,-1]]=levels[[0,-1]]+14.
    # Variables are aircraft altitude at every knot, time between successive knots.
    dz=np.diff(np.eye(n),axis=0);eye=np.eye(n-1)
    G=np.block([[dz,-up*eye],[-dz,-down*eye]])
    c=np.r_[np.zeros(n),np.ones(n-1)]
    bounds=list(zip(lo,hi))+[(s/horizontal,None) for s in ds]
    opt=linprog(c,A_ub=G,b_ub=np.zeros(len(G)),bounds=bounds,method='highs')
    assert opt.success
    assert np.max(G@opt.x)<1e-6
    return opt.fun,levels,lo,hi,opt.x[:n],ds
def run():
    data=pd.read_csv(ROOT/'audit.csv');data=data[(data.split=='confirm')|(data.record_id==SITE)]
    out=[];bands=[]
    for r in data.itertuples():
        f=Path('forecast/routes')/(r.record_id+'.npz')
        if not f.exists():continue
        p=np.load(f)['routes'][0]
        tq=TerrainQuery(V3/'scenes'/r.record_id/'scene_meta.json')
        assert np.max(abs(p[:,:,1]))<130
        for surface in (0.,10.,20.):
            for cap,up,dn in [(30.,3.,3.),(40.,3.,3.),(30.,7.5,4.),(40.,7.5,4.)]:
                vals=[]
                for l,leg in enumerate(p):
                    sec,h,lo,hi,z,ds=bound(leg,tq,surface,cap,up,dn)
                    vals.append(sec)
                    if r.record_id==SITE:
                        for i in range(len(h)):
                            bands.append(dict(leg=l,canopy=surface,cap=cap,up=up,down=dn,x=leg[i,0],y=leg[i,1],surface=h[i],low=lo[i],high=hi[i],min_time_z=z[i]))
                lower=sum(vals)*r.platform_laps
                out.append(dict(record_id=r.record_id,agree=r.agree,canopy=surface,cap=cap,up=up,down=dn,empty_min_s=vals[0],loaded_min_s=vals[1],repeated_min_s=lower,real_s=r.obs_s,incompatible=bool(lower>r.obs_s+1)))
    a=pd.DataFrame(out)
    print(a[a.record_id!=SITE].groupby(['canopy','cap','up']).incompatible.agg(['size','sum']))
    print(a[a.record_id==SITE].to_string(index=False))
    a.to_csv(ROOT/'height_bounds.csv',index=False)
    pd.DataFrame(bands).to_csv(ROOT/'profiles.csv',index=False)
if __name__=='__main__':run()
