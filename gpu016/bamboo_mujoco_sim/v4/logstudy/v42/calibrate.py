"""Preregister groups separately from training. Use only a deidentified subset for outputs."""
import hashlib,itertools,json
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).parent.resolve()
OLD=ROOT.parent/'align'
def freeze():
    x=pd.read_csv(OLD/'queue.csv',usecols=['code','model']).merge(pd.read_csv(ROOT.parent/'sample.csv',usecols=['code','site_id']),on='code',validate='one_to_one')
    assert len(x)==24 and x.site_id.notna().all()
    assert x.groupby('site_id').model.nunique().max()==1
    selected=[]
    for m,g in x.groupby('model'):
        sites=sorted(g.site_id.unique())
        count=g.site_id.value_counts()
        groups=[a for n in range(1,len(sites)) for a in itertools.combinations(sites,n) if 3<=sum(count[s] for s in a)<=len(g)-3]
        chosen=min(groups,key=lambda a:(abs(sum(count[s] for s in a)-len(g)/3),hashlib.sha256(('v42|'+'|'.join(a)).encode()).digest()))
        selected.extend(chosen)
    x['fold']=np.where(x.site_id.isin(selected),'test','train')
    x['group']=x.site_id.astype('category').cat.codes
    assert (x.groupby('group').fold.nunique()==1).all()
    x=x.drop(columns='site_id')
    x.to_csv(ROOT/'split.csv',index=False)
    print(x.groupby(['model','fold']).group.agg(['size','nunique']).to_string(),flush=True)
    return x

def train(row):
    path=OLD/'runs'/row.code
    old=json.loads((path/'engine.json').read_text())
    n=old['requested_laps']
    d=pd.read_csv(OLD/'evaluated'/row.code/'matched.csv',usecols=['elapsed_s','speed_ms','vz_ms'])
    def motion(t,vxy,vz):
        dt=np.diff(t)
        ok=np.isfinite(vxy[:-1])&np.isfinite(vz[:-1])&(dt>0)&(dt<=.5)
        slow=(np.hypot(vxy[:-1],vz[:-1])<1)&ok
        return dt[slow].sum(),(dt[ok]*abs(vz[:-1][ok])).sum()
    ot,ov=motion(d.elapsed_s.to_numpy(),d.speed_ms.to_numpy(),d.vz_ms.to_numpy())
    with np.load(path/'telemetry.npz') as tel:
        st,sv=motion(tel['t'],np.linalg.norm(tel['uav_vel'][:,:2],axis=1),tel['uav_vel'][:,2])
    return dict(code=row.code,group=row.group,model=row.model,
        extra_slow_s=(ot-st)/n,extra_vertical_m=(ov-sv)/n,
        up_cap=d.vz_ms[d.vz_ms>1].quantile(.95),down_cap=(-d.vz_ms[d.vz_ms< -1]).quantile(.95))
def fit(x):
    d=pd.DataFrame([train(r) for r in x[x.fold=='train'].itertuples()])
    d.to_csv(ROOT/'train.csv',index=False)
    params={}
    for model,f in d.groupby('model'):
        # Medians by site prevent a single site with multiple visits dominating.
        a=f.groupby('group').median(numeric_only=True).median()
        delta=float(np.clip(a.extra_slow_s/2,0,15))
        p=dict(cruise_clearance_m=float(np.clip(17.5+a.extra_vertical_m/4,17.5,35)),
               hook_dwell_s=5.5+delta,release_dwell_s=4.5+delta,
               up_cap=float(np.clip(a.up_cap,2.8,7.5)),down_cap=float(np.clip(a.down_cap,2.5,4)))
        params[model]=p
    (ROOT/'params.json').write_text(json.dumps(params,allow_nan=False,indent=2))
    print(params,flush=True)
if __name__=='__main__':fit(freeze())
