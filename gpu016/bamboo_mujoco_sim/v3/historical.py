"""Spatial adaptation with strictly older, non-target flights. Not cold-start."""
from tracks import *
from prepare import base,db
from scipy.spatial import cKDTree
from pyproj import Transformer
from scipy.ndimage import gaussian_filter1d
import sqlite3,zlib
from src.data_eval.kml_track_utils import _rdp_simplify
cols=['record_id','base_lon','base_lat','far_lon','far_lat','range_m','datetime_bjt','model','sample_bamboo_main']
d=pd.read_parquet(next(base.glob('02*parquet')),columns=cols)
q=pd.read_csv('truth.csv').merge(d[['record_id','datetime_bjt']],validate='1:1')
conn=sqlite3.connect('file:'+db+'?mode=ro',uri=True)
ids={r[0] for r in conn.execute('select r from records')}
d=d[d.sample_bamboo_main & d.record_id.isin(ids)&~d.record_id.isin(q.record_id)&d.range_m.between(45,850)].dropna().reset_index(drop=True)
tr=Transformer.from_crs(4326,32648,always_xy=True)
def xy(g,p):return np.stack(tr.transform(g[p+'_lon'],g[p+'_lat']),axis=1)
tree=cKDTree(np.c_[xy(d,'base'),xy(d,'far')])
cand=tree.query_ball_point(np.c_[xy(q,'base'),xy(q,'far')],r=35,p=np.inf)
want=set()
lists=[]
for r,c in zip(q.itertuples(),cand):
 h=d.iloc[c];h=h[h.datetime_bjt<r.datetime_bjt-pd.Timedelta(minutes=30)].sort_values('datetime_bjt',ascending=False).head(10)
 lists.append(list(h.itertuples()));want.update(h.record_id)
print('candidates',len(want),flush=True)
cache={};want=list(want)
for i in range(0,len(want),500):
 k=want[i:i+500]
 for rid,raw in conn.execute('SELECT records.r,geometry.data FROM records JOIN geometry USING(hash) WHERE records.r IN ('+','.join(['?']*len(k))+')',k):
  pts=json.loads(zlib.decompress(raw))
  if len(pts)==1:cache[rid]=np.asarray(pts[0])[:,:2]
out={};hist={}
for r,c in zip(q.itertuples(),lists):
 refs=[];sources=[]
 for h in c:
  if h.record_id not in cache:continue
  if h.record_id not in hist:
   path,span=local(h,cache[h.record_id]);laps=split(path,span)
   hist[h.record_id]=None
   if laps:
    v=np.median([[arc(u)[:,1],arc(w)[:,1]] for u,w in laps],axis=0)
    if np.max(abs(v))<min(.45*span,70):hist[h.record_id]=v
  v=hist[h.record_id]
  if v is None:continue
  refs.append(v);sources.append([h.record_id,str(h.datetime_bjt)])
  if len(refs)>=5:break
 if refs:
  pred=gaussian_filter1d(np.median(refs,axis=0),2,axis=1)
  pred*=np.minimum(1,np.sin(np.linspace(0,np.pi,N))*2.4)
  legs=[]
  for i,row in enumerate(pred):
   x=np.linspace(0,r.range_m,N)
   legs.append(_rdp_simplify(np.stack([x if i==0 else x[::-1],row],1),tol_m=.9).tolist())
  out[r.record_id]=dict(sources=sources,target=str(r.datetime_bjt),waypoints_to_B=legs[0],waypoints_to_A=legs[1])
Path('prior.json').write_text(json.dumps(out))
print('predictions',len(out),flush=True)
