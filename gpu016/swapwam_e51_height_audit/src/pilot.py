from pathlib import Path
import numpy as np,pandas as pd,json,sys,time
from scipy.ndimage import minimum_filter1d
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
raw=Path("raw")
out=Path("stats")
sites=Path("/data/bamboo_mujoco_sim/zhushan_env/scenes_20")
target=['A0058_S0002','A0058_S0024']
meta={k:json.loads((sites/k/'scene_meta.json').read_text()) for k in target}
def scanfiles(f):
 with np.load(f,allow_pickle=False) as d:info,a=d['info'],d['a']
 l=0
 for j,n,site in info:
  r=l+int(n); yield int(j),site,a[l:r].T.astype('d');l=r
 assert l==len(a)
def maxpersist(y,t):
 # Peak threshold that remained exceeded for 2 seconds, without bridging gaps or NaNs.
 if len(t)<21:return np.nan
 w=minimum_filter1d(np.where(np.isfinite(y),y,-np.inf),21)[10:-10]
 ix=np.diff(t)
 ok=(t[20:]-t[:-20]>=1.999)&(t[20:]-t[:-20]<=2.001)
 bad=np.r_[0,np.cumsum((ix>.151)|(ix<.049))]
 ok&=bad[20:]==bad[:-20]
 z=np.max(w,where=ok,initial=-np.inf)
 return z if np.isfinite(z) else np.nan
def stats(d,c,y,t):
 keep=np.isfinite(y);n=int(keep.sum())
 d[c+'n']=n
 if n:
  a=y[keep]
  d[c+'peak']=a.max();d[c+'s2']=maxpersist(y,t)
  d[c+'30']=int((a>30).sum());d[c+'35']=int((a>35).sum())
  d[c+'120']=int((a>120).sum())
def heights(ar):
 t,x,y,h,r,v,u,w,rt,mo,z,b=ar
 anchor=(t<=10)&(v<1)&(np.abs(h)<=1.5)&np.isfinite(z)
 if not anchor.any():return None
 z0=np.median(z[anchor])
 return z0+h-z,b,z0,anchor
def study(f):
 rows=[]
 for j,s,a in scanfiles(f):
  t,x,y,h,r,v,u,w,rt,mo,z,b=a
  d=dict(id=j,patch=s,dem=np.isfinite(z).sum(),cover=np.isfinite(b).sum(),anchor=0)
  rows.append(d)
  if not s and (np.isfinite(z).mean()<.9 or np.isfinite(h).mean()<.75):continue
  m=heights(a)
  if m is None:continue
  g,b,z0,an=m
  val=np.isfinite(h)
  travel=v>=3
  load=(w>20)&travel
  radar=np.where((r>0)&(r<100),r,np.nan)
  d.update(anchor=int(an.sum()),z0=z0,zspan=np.ptp(z[an]),gneg=(g<-5).sum(),close=float(np.nanmedian(g[-min(70,len(g)):])) if np.isfinite(g[-min(70,len(g)):]).any() else np.nan,move=travel.sum(),missing=(travel&~val).sum(),load=load.sum(),rad100=(r>=100).sum(),zmiss=(val&~np.isfinite(z)).sum(),bmiss=(val&~np.isfinite(b)).sum(),hjump=int(((np.abs(np.diff(h))>2.0)&(np.diff(t)<.15)).sum()))
  stats(d,'g',g,t);stats(d,'h',h,t);stats(d,'r',radar,t)
  if not s:continue
  c=g-b
  d['cneg']=(c<-5).sum();d['movebad']=int(((c<-5)&travel).sum())
  d['bmax']=float(np.nanmax(b));d['rtk2']=(rt==2).mean()
  stats(d,'c',c,t)
  for k,ht in [('h',h),('g',g),('c',c),('r',radar)]:
   stats(d,'l'+k,np.where(load,ht,np.nan),t)
   stats(d,'m'+k,np.where(travel,ht,np.nan),t)
  zmask=travel & np.isfinite(c+radar) & (radar<=60)
  d['dual']=maxpersist(np.where(zmask,np.minimum(c,radar),np.nan),t)
  d['dualn']=int(zmask.sum());d['dual30']=int((zmask&(c>30)&(radar>30)).sum())
  for k,ht in [('h',h),('g',g),('c',c),('r',radar)]:
   if zmask.any():
    d['med'+k]=np.median(ht[zmask]);d['p95'+k]=np.percentile(ht[zmask],95)
    d['err'+k]=np.median(abs(ht[zmask]-radar[zmask]))
  for jsite in target:
   u,v0=meta[jsite]['lon_lat_A'];u1,v1=meta[jsite]['lon_lat_B']
   m1=np.hypot((x-u)*97600,(y-v0)*110830);m2=np.hypot((x-u1)*97600,(y-v1)*110830)
   k=jsite[-2:];d['a'+k]=float(np.nanmin(m1)) if np.isfinite(m1).any() else np.nan
   d['b'+k]=float(np.nanmin(m2)) if np.isfinite(m2).any() else np.nan
   d['d'+k]=max(d['a'+k],d['b'+k])
 return rows
def run():
 for _ in range(500):
  if (raw/'scan.json').exists():break
  time.sleep(1)
 assert (raw/'scan.json').exists()
 tab=pd.read_csv(raw/'universe.csv',low_memory=False,keep_default_na=False,na_values=['']).set_index('id')
 assert len(tab)==83128 and tab.index.is_unique
 files=list(sorted(raw.glob('part*.npz')))
 a=[]
 with ProcessPoolExecutor(5) as pool:
  for i,r in enumerate(pool.map(study,files)):
   a.extend(r)
   if not i%10:print('finished',i,len(files),len(a))
 z=pd.DataFrame(a).set_index('id')
 assert z.index.is_unique and len(z)==json.load(open(raw/'scan.json'))['dem_subset']
 assert (tab.loc[z.hn.dropna().index,'hn']==z.hn.dropna()).all(); t=tab.join(z.drop(columns='hn')); t['base']=(t.gps==1)&(t.laps>=1)&(t.dtmax<=.5)&(t.back==0)&(t.hn/t.frames>=.9)&(t.frames>=100)&(t.move>=50)&(t.load>=21)&(t.anchor>=1)&(t.zspan<=3)&(t.hjump==0)&(t.zmiss==0)&(t.missing/t.move<=.05)
 t['both']=t.base&(t.bmiss==0)&(t.cn==t.hn)
 t['strong']=t.both&(t.fix>=.9)&(t.anchor>=3)&(t.movebad==0)&(t.gneg==0)&(t.missing/t.move<=.01)
 t.to_parquet(out/'internal.parquet')
 print(t[['base','both','strong']].sum())
 print(t[t.both].groupby(['patch','model']).size())
 print('COMPLETE')
if __name__=='__main__':run()

