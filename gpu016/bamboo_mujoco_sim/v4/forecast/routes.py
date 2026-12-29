"""Build first-return route proposals. Only the evaluator may see future laps."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
ROOT=Path(__file__).resolve().parent
V=ROOT.parents[1]/"v3"
sys.path.insert(0,str(V))
from tracks import arc, N
from src.data_eval.kml_track_utils import _rdp_simplify

def records():
    d=pd.read_csv(V/'truth.csv').merge(pd.read_csv(V/'audit.csv'),validate='1:1')
    d.loc[d.record_id.isin(pd.read_csv(V/'confirm_ids.csv').record_id),'split']='confirm'
    assert len(d)==2633 and (d.split=='confirm').sum()==82
    return d

def causal_prefix(xy,span=None):
    """End at FIRST A zone re-entry after B, never use future closest A.
    If B is unknown, wait for radial excursion >=45m and a full return."""
    a=np.linalg.norm(xy-xy[0] if span is None else xy,axis=1)
    if span is None:
        peak=np.maximum.accumulate(a)
        ok=np.flatnonzero((peak>=45)&(a<=np.clip(.22*peak,12,50)))
        if not ok.size: return None
        end=ok[0]; b=a[:end+1].argmax()
    else:
        radius=np.clip(.22*span,12,50)
        db=np.linalg.norm(xy-[span,0],axis=1)
        atB=np.flatnonzero(db<=radius)
        if not atB.size or a[0]>radius:return None
        ok=np.flatnonzero(a[atB[0]:]<=radius)
        if not ok.size:return None
        end=atB[0]+ok[0]; b=db[:end+1].argmin()
    return int(b),int(end)

def inputs(prefix,b,span,prior=None):
    """The only data used by the predictor are known endpoints and raw prefix."""
    full=np.stack([arc(prefix[:b+1]),arc(prefix[b:])])
    x=np.linspace(0.,span,N)
    line=np.zeros((2,N,2));line[0,:,0]=x;line[1,:,0]=x[::-1]
    curves=[]
    for leg in (prefix[:b+1],prefix[b:][::-1]):
        keep=leg[(leg[:,0]>0)&(leg[:,0]<span)]
        keep=keep[np.argsort(keep[:,0],kind='stable')]
        curves.append(np.interp(x,np.r_[0.,keep[:,0],span],np.r_[0.,keep[:,1],0.]))
    prev=None
    if prior:
        prev=np.stack([np.interp(x,*np.array(prior[key])[::step].T) for key,step in
                       [('waypoints_to_B',1),('waypoints_to_A',-1)]])
    return line,full,np.asarray(curves),prev

def predict(features,sigma=1.,cross=.1,shrink=.05,history=0.,ensemble=False):
    line,_,obs,prev=features
    y=gaussian_filter1d(obs,sigma,axis=1,mode='nearest') if sigma else obs.copy()
    y=(1.-shrink)*((1.-cross)*y+cross*y[::-1])
    if history and prev is not None:y=(1.-history)*y+history*prev
    k=5 if ensemble else 1
    r=np.repeat(line[None],k,axis=0)
    r[:,:, :,1]=np.stack([y[0],y[1,::-1]])
    if ensemble:
        # Paired round trips; lateral common and differential perturbations.
        scale=np.clip(.017*line[0,-1,0],2.,8.)
        r[1:,:,:,1]+=np.array([[1,1],[-1,-1],[1,-1],[-1,1]])[:,:,None]*scale*np.sin(np.linspace(0,np.pi,N))
    r[:,:,[0,-1],1]=0.
    return r if ensemble else r[0]

def generate(r):
    xy=np.load(V/'refs'/(r.record_id+'.npz'))['xy']
    cut=causal_prefix(xy,r.span)
    if cut is None:return None
    b,e=cut
    feat=inputs(xy[:e+1],b,r.span)
    routes=predict(feat,ensemble=True)
    assert np.isfinite(routes).all() and np.allclose(routes[:,:,0],routes[:,::-1,-1])
    np.savez_compressed(ROOT/'routes'/(r.record_id+'.npz'),routes=routes,copy=feat[1],line=feat[0],end=e,b=b)
    return {k:_rdp_simplify(leg,tol_m=.9).tolist() for k,leg in zip(('waypoints_to_B','waypoints_to_A'),routes[0])}

if __name__=='__main__':
    (ROOT/'routes').mkdir(exist_ok=True)
    d=records()
    z=d[d.detected>=2].sort_values('split',kind='stable')
    out={}
    for r in z.itertuples():
        v=generate(r)
        if v:out[r.record_id]=v
    print('usable',len(out),'multi',len(z),flush=True)
    (ROOT/'waypoints.json').write_text(json.dumps(out,separators=(',',':')))
