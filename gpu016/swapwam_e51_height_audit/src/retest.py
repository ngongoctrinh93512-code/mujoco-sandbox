from legs import *
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter1d
def recheck(f):
 cases=[]; paths=[];complete=[]
 for j,s,a in scanfiles(f):
  if j not in wants:continue
  t,x,y,h,r,v,u,w,rt,mo,z,b=a
  if j in nearid:
   for k in target:
    p=meta[k];A,B=p["lon_lat_A"],p["lon_lat_B"]
    dist=lambda P: np.hypot((x-P[0])*97600.,(y-P[1])*110830.)
    da,db=dist(A),dist(B)
    if np.nanmin(da)>200:continue
    good=(np.isfinite(x)&np.isfinite(y))
    aa=(da<=20)&good;bb=(db<=20)&good
    if aa.any() and bb.any():
     pairs=[(l,e) for l,e in loads(w) if max(np.nanmin(db[l:e]),np.nanmin(da[l:e]))<=20]
     complete.append(dict(id=j,site=k,nlegs=len(pairs),qual=int(j in valid),frames=len(t)))
  if j not in valid:continue
  g,b,z0,an=heights(a);c=g-b
  pr=dict(id=j)
  zmask=(v>=3)&np.isfinite(c+r)&(r>0)&(r<=60)
  lmask=zmask & (w>20)
  tc=t.astype('d')
  for prefix,mask in [('travel',zmask),('cargo',lmask)]:
   for suff,cond in [('pair',mask),('agree',mask&(abs(r-c)<=5))]:
    pr[prefix+suff]=maxpersist(np.where(cond,np.minimum(c,r),np.nan),tc)
   pr[prefix+'both_n']=int(mask.sum())
   pr[prefix+'agr_n']=int(((abs(r-c)<=5)&mask).sum())
   pr[prefix+'rad']=maxpersist(np.where(mask,r,np.nan),tc)
   pr[prefix+'rawGt']=int(((r>30)&mask).sum())
  pr['valid_n']=int(np.isfinite(c).sum());pr['rad_invalid']=int(((r>=100)|(r<0)|~np.isfinite(r)).sum())
  pr['switch']=int(((r>=100)&(g>55)).sum())
  pr['capless']=int((r>=100).sum())
  pr['sensor99']=int(((r>60)&(r<100)).sum())
  pr['ground_neg']=int((g<-5).sum());pr['can_neg']=int((c<-5).sum())
  for tag,values in zip('hgcr',[h,g,c,r]):
   g1=values[zmask]
   if g1.size:pr['offset'+tag]=np.median(abs(g1-r[zmask]))
   full=(v>=3)&(w>20)&np.isfinite(c)
   raw=values[full & ((r>0)&(r<=60) if tag=='r' else True)]
   if len(raw):
    pr[tag+'lt30']=sum((raw>28)&(raw<=30))
    pr[tag+'gt30']=sum((raw>30)&(raw<=32))
    pr[tag+'num']=len(raw)
    pr[tag+'n30']=sum(raw>30)
  cases.append(pr)
  if j not in selected:continue
  for l,e in loads(w):
   if (j,l) not in keys: continue
   p=slice(l,e)
   xx,yy=x[p]*97600,y[p]*110830
   X=uniform_filter1d(xx,11);Y=uniform_filter1d(yy,11)
   prog=np.r_[0,np.cumsum(np.hypot(np.diff(X),np.diff(Y)))]
   q=np.linspace(0,prog[-1],21); path=np.c_[np.interp(q,prog,X),np.interp(q,prog,Y)]
   mask=(v[p]>3)&(w[p]>20)&np.isfinite(c[p])
   d=dict(id=j,i=l)
   for tag,values in zip('hgcr',[h,g,c,r]):
    good=mask & ((r[p]>0)&(r[p]<=60) if tag=='r' else True)
    val=values[p][good]
    if len(val)>=21:
     d['spread'+tag]=np.percentile(val,90)-np.percentile(val,10)
     d['med'+tag]=np.median(val)
     d['run'+tag]=maxpersist(np.where(good,values[p],np.nan),t[p])
   d['simul']=maxpersist(np.where(mask&(r[p]>0)&(r[p]<=60),np.minimum(c[p],r[p]),np.nan),t[p])
   d['agree']=maxpersist(np.where(mask&(r[p]>0)&(r[p]<=60)&(abs(c[p]-r[p])<=5),np.minimum(c[p],r[p]),np.nan),t[p])
   d['fallback']=np.mean(r[p][mask]>=100) if mask.any() else np.nan
   paths.append((d,path))
 return cases,paths,complete
if __name__=='__main__':
 tab=pd.read_parquet(out/'internal.parquet')
 legs=pd.read_parquet(out/'legs.parquet')
 selected=set(tab[tab.both&tab.model.eq('T100S')].index)
 legs=legs[legs.id.isin(selected)]
 keys=set(zip(legs.id,legs.i)); valid=set(tab[tab.both].index)|set(tab[(tab.indexed.isin(target))&tab.base].index)
 nearid=set(tab[tab.dem>0].index);wants=nearid|valid
 rows=[];paths=[];checks=[]
 with ProcessPoolExecutor(5) as pool:
  for p,q,s in pool.map(recheck,sorted(raw.glob('part*.npz'))):rows+=p;paths+=q;checks+=s
 assert len(valid)==len(rows) and len(paths)==len(keys)==len(legs)
 pd.DataFrame(rows).set_index('id').to_parquet(out/'extra.parquet')
 print('passes both pads within 20m',checks[:6],len(checks))
 X=np.stack([p[1] for p in paths]); tree=cKDTree(X[:,0])
 ids=np.full(len(X),-1);n=0
 for i in range(len(X)):
  if ids[i]>=0:continue
  nn=np.array(tree.query_ball_point(X[i,0],10))
  nn=nn[(ids[nn]<0)&(np.linalg.norm(X[nn,-1]-X[i,-1],axis=1)<=10)]
  dist=np.linalg.norm(X[nn]-X[i],axis=2).mean(1)
  ids[nn[dist<=5]]=n;n+=1
 assert (ids>=0).all()
 df=pd.DataFrame([p[0] for p in paths]);df['cluster']=ids
 leg=legs.merge(df,on=['id','i'],validate='one_to_one')
 assert len(leg)==len(legs)
 leg.to_parquet(out/'targetlegs.parquet')
 print('CLUSTERS',n)
 print('DONE')
