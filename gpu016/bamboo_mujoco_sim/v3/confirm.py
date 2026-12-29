from prepare import *
from pathlib import Path
import hashlib
d=pd.read_csv('truth.csv');prev=d[d.split!='geometry']
cand=d[(d.split=='geometry')&~d.site_id.isin(prev.site_id)].copy()
tr=Transformer.from_crs(4326,32648,always_xy=True)
def xy(f,p):return np.stack(tr.transform(f[p+'_lon'],f[p+'_lat']),axis=1)
tree=cKDTree(np.vstack([xy(prev,p) for p in ['base','far']]))
cand['separation']=np.minimum(*[tree.query(xy(cand,p))[0] for p in ['base','far']])
cand=cand[cand.separation>=500].sample(frac=1,random_state=4851).drop_duplicates('site_id').head(128)
print('new sites',len(cand),'min sep',cand.separation.min(),flush=True)
jobs=pd.read_csv('jobs.csv')
cand[['record_id','separation']].to_csv('confirm_ids.csv',index=False)
rows=pd.concat([cand[jobs.columns],jobs])
rows.to_csv('validation_jobs.csv',index=False)
assert rows.record_id.is_unique
