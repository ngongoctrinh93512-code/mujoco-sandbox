from pilot import *
from scipy.ndimage import uniform_filter1d
def loads(w):
 def intervals(m):
  ok=np.diff(np.r_[False,m,False].astype(np.int8))
  return [(i,j) for i,j in zip(np.flatnonzero(ok==1),np.flatnonzero(ok==-1)) if j-i>=20]
 events=sorted([(i,1) for i,_ in intervals(w>20)]+[(i,0) for i,_ in intervals(w<10)])
 start=None
 for i,on in events:
  if on and start is None:start=i
  elif not on and start is not None:
   if i-start>=80:yield start,i
   start=None
def closest(x,y,k):
 p=meta[k]
 def dist(x,y,pt):
  u,v=p['lon_lat_'+pt];return np.hypot((x-u)*97600.,(y-v)*110830.)
 return max(dist(x[0],y[0],'B'),dist(x[-1],y[-1],'A'))
def sample(f):
 rows=[]
 for j,s,a in scanfiles(f):
  if not s or j not in allowed:continue
  m=heights(a)
  if m is None:continue
  t,x,y,h,r,v,u,w,rt,mo,z,b=a
  g,b,z0,_=m;c=g-b
  for l,e in loads(w):
   p=slice(l,e);dt=np.diff(t[p])
   if (dt<.01).any() or (dt>.5).any() or not np.isfinite(g[p]).mean()>=.95 or not np.isfinite(b[p]).all():continue
   X=x[p];Y=y[p]
   if not np.isfinite(X+Y).all():continue
   d=np.hypot((X[0]-X[-1])*97600.,(Y[0]-Y[-1])*110830.)
   if d<50:continue
   dx=np.diff(X)*97600;dy=np.diff(Y)*110830
   if np.any(np.hypot(dx,dy)>3+23*dt): continue
   L=np.hypot(uniform_filter1d(dx,11),uniform_filter1d(dy,11))
   if L.sum()>d*2.5:continue
   q=np.r_[0,L.cumsum()]/L.sum()
   use=(q>.1)&(q<.9)&(v[p]>3)
   if use.sum()<21:continue
   mode='manual' if (mo[p][use]==1).all() else 'auto' if (mo[p][use]==4).all() else 'mixed'
   delta=np.abs((X-X[0])*97600*(Y[-1]-Y[0])*110830-(Y-Y[0])*110830*(X[-1]-X[0])*97600)/d
   row=dict(id=j,i=l,near=s,d=d,latmax=delta.max(),mode=mode,kg=np.nanmedian(w[p]),n=e-l,fix2=(rt[p]==2).mean(),allowall=bool(full[j]))
   for k in target:row[k[-2:]]=closest(X,Y,k)
   rr=np.where((r[p]>0)&(r[p]<=60),r[p],np.nan)
   for field,arr in zip('hgcr',[h[p],g[p],c[p],rr]):
    stats(row,field,arr,t[p])
   row['dual']=maxpersist(np.minimum(rr,c[p]),t[p])
   row['radcov']=np.isfinite(rr).mean()
   rows.append(row)
 return rows
if __name__=='__main__':
 data=pd.read_parquet(out/'internal.parquet');allowed=set(data.index[data.base & (data.cover>0)]);full=data.both.to_dict()
 rows=[]
 with ProcessPoolExecutor(4) as pool:
  for a in pool.map(sample,sorted(raw.glob('part*.npz'))):rows.extend(a)
 legs=pd.DataFrame(rows)
 legs.to_parquet(out/'legs.parquet')
 print(len(legs),legs.id.nunique())
 for k in target:
  for lim in [10,20,30,50,100]:
   a=legs[legs[k[-2:]]<=lim]
   print(k,lim,len(a),a.id.nunique(),a[['d','kg','latmax','gs2','cs2','rs2']].median().round(2).tolist(),[(c,int(sum(a[c]>30))) for c in ['gs2','cs2','hs2','rs2','dual']])
 print('DONE')
