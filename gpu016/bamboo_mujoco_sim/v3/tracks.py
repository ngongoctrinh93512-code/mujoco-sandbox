"""Directed, legwise evaluation. References are never imported by simulate.py."""
from pathlib import Path
import numpy as np, pandas as pd, json,gzip,hashlib
from pyproj import Geod
from scipy.spatial.distance import cdist
geod=Geod(ellps='WGS84')
N=51
def local(r,pts):
 az,_,d=geod.inv(r.base_lon,r.base_lat,r.far_lon,r.far_lat)
 a,_,dist=geod.inv(np.full(len(pts),r.base_lon),np.full(len(pts),r.base_lat),pts[:,0],pts[:,1])
 ang=np.radians(az-a)
 return np.column_stack([dist*np.cos(ang),dist*np.sin(ang)]),d
def arc(p):
 s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
 if s[-1]<1e-5:raise ValueError('degenerate leg')
 return np.array([np.interp(np.linspace(0,s[-1],N),s,x) for x in p.T]).T
def split(p,d):
 # Consecutive visits of the same type collapse to the closest observation.
 radius=min(50,max(12,.22*d))
 a=np.linalg.norm(p,axis=1);b=np.linalg.norm(p-[d,0],axis=1)
 visits=[]
 for i in np.flatnonzero(np.minimum(a,b)<=radius):
  label=int(a[i]>b[i]);dist=min(a[i],b[i])
  if not visits or visits[-1][0]!=label:visits.append((label,i,dist))
  elif dist<visits[-1][2]:visits[-1]=(label,i,dist)
 return [(p[i:j+1],p[j:k+1]) for (l,i,_),(_,j,_),(_,k,_) in zip(visits,visits[1:],visits[2:]) if l==0]
def frechet(D):
 # monotone discrete Frechet DP, vectorized over paired legs
 prev=np.full((len(D),D.shape[2]+1),np.inf);prev[:,0]=0.
 for row in D.transpose(1,0,2):
  cur=np.full_like(prev,np.inf)
  for j in range(1,cur.shape[1]):
   cur[:,j]=np.maximum(row[:,j-1],np.minimum(cur[:,j-1],np.minimum(prev[:,j],prev[:,j-1])))
  prev=cur
 return prev[:,-1]
def score(pred,truth):
 # pred [2,N,2], truth [laps,2,N,2]. No matching across laps/directions.
 D=np.linalg.norm(pred[None,:,:,None,:]-truth[:,:,None,:,:],axis=-1).reshape(-1,N,N)
 # Point-to-polyline, symmetric. Nearest sample has discretization error at large spans.
 def directed(p,q):
  v=np.diff(q,axis=-2)
  delta=p[...,None,:]-q[...,None,:-1,:]
  t=np.clip((delta*v[...,None,:,:]).sum(-1)/np.maximum(1e-12,(v*v).sum(-1)[...,None,:]),0,1)
  return np.linalg.norm(delta-t[...,None]*v[...,None,:,:],axis=-1).min(-1)
 dist=np.concatenate([directed(pred,truth),directed(truth,pred)],axis=-1)
 return dict(cte=np.median(dist),p90=np.quantile(dist,.9),along=np.mean(np.linalg.norm(pred-truth,axis=-1)),
             frechet=np.median(frechet(D)),empty=np.median(dist[:,0]),loaded=np.median(dist[:,1]))
def physical(file):
 a=np.load(file);pos=a['uav_pos'][:,:2];phase=a['phase']
 return np.stack([arc(pos[phase==k]) for k in ('CRUISE_TO_B','CLIMB_CRUISE_TO_A')])
def extract():
 d=pd.read_csv('truth.csv').set_index('record_id')
 refs=Path('refs');refs.mkdir(exist_ok=True)
 rows=[];pairs=[];ids=set()
 with gzip.open('tracks.gz') as f:
  for line in f:
   rid,shard,sha,nt,parts=json.loads(line);assert rid not in ids;ids.add(rid)
   r=d.loc[rid];assert len(parts)==1
   pts=np.array([list(map(float,p.split(','))) for p in parts[0].split()])
   xy,span=local(r,pts);laps=split(xy,span)
   z=pts[:,2] if pts.shape[1]>2 else np.array([np.nan])
   item=dict(record_id=rid,shard=shard,sha256=sha,when=nt,z_nonzero=np.sum(np.isfinite(z)&(z!=0)),npts=len(xy),span=span,detected=len(laps),start_error=np.linalg.norm(xy[0]),length_ratio=np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()/max(1,r.trajectory_length_m))
   if laps:
    ref=np.array([[arc(u),arc(v)] for u,v in laps])
    np.savez_compressed(refs/(rid+'.npz'),xy=xy,legs=ref)
    q=np.linspace([0,0],[span,0],N);direct=np.stack([q,q[::-1]])
    pairs.append((item,direct,ref))
   rows.append(item)
 assert ids==set(d.index)
 import multiprocessing as mp
 with mp.Pool(6) as pool:
  for (i,_,_),s in zip(pairs,pool.starmap(score,[(p,t) for _,p,t in pairs],chunksize=12)):i.update({'line_'+k:v for k,v in s.items()})
 pd.DataFrame(rows).to_csv('audit.csv',index=False)
if __name__=='__main__':extract()
