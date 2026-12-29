"""Micro-action validation on platform-labelled spread sorties. stdout is JSON; never writes raw data."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
import json,sys,glob
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'统一轨迹面板_20261001'
R=ROOT.parents[1]/'顺利2023/博士论文数据/2023数据补充/南平市机手数据补充/飞手账号'
sources=[next(P.glob(s+'/parquet_10hz')) for s in ('16服务器回传_20261219*','余晓韦全量10Hz补采*')]
meta=pd.concat([pd.read_parquet(s/'flights_index.parquet',columns=['rid','op_bucket','drone_type','gps_cross_qc_pass','start_ts_ms']) for s in sources])
meta=meta[meta.op_bucket=='spread'].copy()
meta['date']=pd.to_datetime(meta.start_ts_ms,unit='ms',utc=True).dt.tz_convert('Asia/Shanghai').dt.date
assert meta.rid.is_unique
files=sorted(list(R.glob('*/原始接口/*/记录列表/flight_records_all.json'))+list(P.glob('15服务器*/数据/*/原始接口/*/记录列表/flight_records_all.json')))
want=set(meta.rid)
records=[]
for i,f in enumerate(files):
    for x in json.loads(f.read_text()):
        if x.get('serial_number') in want and x.get('usage_type')==1:
            records.append((x['serial_number'],x.get('manual_mode'),x.get('mode_name'),i))
a=pd.DataFrame(records,columns=['rid','manual','label','src']).drop_duplicates().merge(meta,on='rid')
assert not a.drop_duplicates(["rid","manual","label"]).rid.duplicated().any()
a=a.drop_duplicates("rid")
out={'spread':len(meta),'api_joined':len(a),'files_checked':len(files),'source_accounts':int(a.src.nunique()),'ambiguous_0':int((a.label==0).sum())}
a=a[((a.label==1)&(a.manual==True))|((a.label==4)&(a.manual==False))]
a=a[a.gps_cross_qc_pass].copy()
out['labeled_qc']=len(a)
# Last 20% of distinct work days within source account, irrespective of action labels.
a['test']=False
for _,s in a.groupby('src'):
    dates=sorted(s.date.unique())
    if len(dates)==1: a.loc[s.index,'test']=True
    else:a.loc[s.index,'test']=s.date>=dates[int(.8*len(dates))]
a=a.reset_index(drop=True)
a['id']=a.index
known=a.set_index('rid').id.to_dict()
out['split']=a.groupby(['drone_type','label','test']).size().to_string()
# Current field and causal 0.5 s difference bins. -1 = unavailable (separate from a measured zero).
SENSORS={
    'spread_valve':([20,50,80,120,180,300],[-40,-10,10,40]),
    'spread_rate':([200,450,550,650,750,850,950,1050,1150],[-150,-25,25,150]),
    'radar_alt_m':([1,2,3,4,5,7,10,15],[-1,-.25,.25,1]),
    'hopper_g':([1000,3000,7000,15000,30000,45000,60000],[-1500,-500,-100,100,500]),
    'swath_m':([4,5,6,7,8,9,10],[-1,-.1,.1,1])
}
def read(f):
    cols=['rid','t_s','vx','vy','vxy','mode','spread_on']+list(SENSORS)
    z=pq.read_table(f,columns=cols,use_threads=False).to_pandas()
    z=z[z.rid.isin(known)].reset_index(drop=True)
    if not len(z):return None
    t=z.t_s.to_numpy(float)
    ids=z.rid.map(known).to_numpy()
    x=z.vx.to_numpy(float);y=z.vy.to_numpy(float);v=z.vxy.to_numpy(float)
    on=(z.spread_on.to_numpy()==1).astype(int); mode=z['mode'].to_numpy()
    sel=np.arange(20,len(t)-20)
    i=sel[(ids[sel-20]==ids[sel+20])&(np.abs(t[sel+20]-t[sel-20]-4)<.01)&(v[sel]>=1)&(v[sel]<=17)&np.isfinite(v[sel-20]+v[sel-10]+v[sel-5]+v[sel+10]+v[sel+20])]
    if not len(i):return None
    def angle(k):
        return np.rad2deg(np.arctan2(x[i]*y[i+k]-y[i]*x[i+k],x[i]*x[i+k]+y[i]*y[i+k]))
    # Non-overlapping 1 s forecast intervals. Sampling clock anchored to each flight.
    s=(np.rint(t[i]*10).astype(int)%10)==0
    on0=on[i];on1=on[i+10];v1=v[i+10]
    future=angle(10)
    st=np.digitize(v[i],[2,4,6,8,10,12,14])+on0*8
    rich=st.copy()
    for vals,bins in [(v[i]-v[i-5],[-.8,-.25,.25,.8]),(abs(angle(-5)),[7,25]),(v[i]-v[i-20],[-1,1]),(on[i-10],[.5])]:
        rich=rich*(len(bins)+1)+np.digitize(vals,bins)
    d=pd.DataFrame(dict(id=ids[i],coarse=st,state=rich,gate=on0,switch=on1!=on0,turn=(abs(future)>=45)&(v1>=1),brake=(v1-v[i]<=-1.5),dv=v1-v[i],mode=mode[i],clock=t[i]))[s]
    j=i[s]
    for sensor,(bins,delta_bins) in SENSORS.items():
        arr=z[sensor].to_numpy(float)
        current=arr[j]
        delta=current-arr[j-5]
        for col,val,cuts in [(sensor,current,bins),(sensor+'_d',delta,delta_bins)]:
            d[col]=np.where(np.isfinite(val),np.digitize(val,cuts),-1).astype(np.int8)
    # Retrospective turn landmarks only. Never passed into predictor.
    # First instant of 45° change over trailing 1 s, >=1 m/s at both ends.
    mask=(np.abs(angle(-10))>=45)&(v[i-10]>=1)&(on[i-20]==1)
    cand=i[mask]
    if len(cand):cand=cand[np.r_[True,(np.diff(cand)>30)|(np.diff(ids[cand])!=0)]]
    # Find the nearest on -> off switch in the +/-2 second window.
    ev=[]
    for j in cand:
        edges=np.flatnonzero(np.diff(on[j-20:j+21])<0)-19
        ev.append((ids[j],v[j-20],v[j-10],v[j],v[j+10],float(edges[np.argmin(abs(edges))])*.1 if len(edges) else np.nan))
    return d,ev
paths=[f for s in sources for f in sorted((s/'trajectories_spread').glob('*.parquet'))]
chunks=[]; events=[]
with ThreadPoolExecutor(min(4,int(os.getenv('N_WORKERS','4')))) as pool:
    for i,b in enumerate(pool.map(read,paths)):
        if b is not None:chunks.append(b[0]);events.extend(b[1])
        if i%32==0:print('micro shards',i+1,'/',len(paths),file=sys.stderr,flush=True)
df=pd.concat(chunks,ignore_index=True)
for field in ['label','test','src','drone_type']:df[field]=a[field].to_numpy()[df.id]
ev=pd.DataFrame(events,columns='id pre2 pre1 center post1 switch_s'.split()).merge(a[['id','label','test','src','drone_type']],on='id')
out['eligible_sorties']=int(df.id.nunique())
out['rows']=len(df)
out['codes']={str(k):int(v) for k,v in df[df.gate==1].groupby(['label','mode']).size().items()}
out['state_coverage']={}
for key,view in [('all',df),('test_manual_open_gate',df[df.test&(df.label==1)&(df.gate==1)]),
                 ('test_manual_closed_gate',df[df.test&(df.label==1)&(df.gate==0)]),
                 ('test_auto_open_gate',df[df.test&(df.label==4)&(df.gate==1)]),
                 ('test_auto_closed_gate',df[df.test&(df.label==4)&(df.gate==0)])]:
    out['state_coverage'][key]=dict(rows=len(view),all_five_current=float((view[list(SENSORS)]>=0).all(axis=1).mean()),
                                **{col:float((view[col]>=0).mean()) for sensor in SENSORS for col in [sensor,sensor+'_d']})
out['state_bins']=SENSORS
def corrections(ref,hold,keys,base,fine,weights,availability_only=False):
    # Two fixed additive passes. Each residual table uses training residuals only.
    def lookup(s):
        coarse=base.reindex(s.coarse).to_numpy()
        missing=~np.isfinite(coarse[:,0])
        if missing.any():coarse[missing]=ref[keys].mean().to_numpy()
        n=weights.reindex(s.state,fill_value=0).to_numpy()[:,None]
        p=fine.reindex(s.state,fill_value=0).to_numpy()
        return (n*p+30*coarse)/(n+30)
    target=ref[keys].to_numpy(dtype=float)
    train_pred=lookup(ref)
    test_pred=lookup(hold)
    for field in ['coarse','state']:
        for sensor in SENSORS:
            for col in [sensor,sensor+'_d']:
                u=ref[field].to_numpy(dtype=np.int64)*16+ref[col].to_numpy(dtype=np.int64)+1
                v=hold[field].to_numpy(dtype=np.int64)*16+hold[col].to_numpy(dtype=np.int64)+1
                if availability_only:
                    u=(u//16)*2+(u%16==0)
                    v=(v//16)*2+(v%16==0)
                count=np.bincount(u,minlength=16*1440)
                for j in range(len(keys)):
                    total=np.bincount(u,weights=target[:,j]-train_pred[:,j],minlength=len(count))
                    gain=.65*total/(count+60.)
                    train_pred[:,j]+=gain[u]
                    test_pred[:,j]+=gain[v]
    test_pred[:,:3]=np.clip(test_pred[:,:3],0.,1.)
    return test_pred
def estimate(d,train,test):
    ref=d.loc[train]
    hold=d.loc[test].copy()
    keys=['switch','turn','brake','dv']
    fine=ref.groupby('state')[keys].agg('mean');weights=ref.groupby('state').size()
    base=ref.groupby('coarse')[keys].agg('mean')
    result={}
    full=corrections(ref,hold,keys,base,fine,weights)
    avail=corrections(ref,hold,keys,base,fine,weights,True)
    for j,k in enumerate(keys):
        b=hold.coarse.map(base[k]).fillna(ref[k].mean())
        w=hold.state.map(weights).fillna(0)
        p=(hold.state.map(fine[k]).fillna(b)*w+30*b)/(w+30)
        binary=k!='dv'
        hold['simple_err']=(b-hold[k])**2 if binary else abs(b-hold[k])
        hold['rich_err']=(p-hold[k])**2 if binary else abs(p-hold[k])
        hold['prediction']=p
        hold['available_err']=(avail[:,j]-hold[k])**2 if binary else abs(avail[:,j]-hold[k])
        hold['full_pred']=full[:,j]
        hold['full_err']=(full[:,j]-hold[k])**2 if binary else abs(full[:,j]-hold[k])
        for name,ix in [('manual1',hold.label==1),('auto4',hold.label==4),('T100S_manual1',(hold.label==1)&(hold.drone_type=='T100S')),('T100S_auto4',(hold.label==4)&(hold.drone_type=='T100S'))]:
            subsets=[('open',hold.gate==0),('close',hold.gate==1)] if k=='switch' else [(k,hold.gate==1)]
            for key,ix2 in subsets:
                z=hold[ix&ix2]
                if not len(z):continue
                group=z.groupby('id')[['simple_err','rich_err','available_err','full_err']].mean()
                metrics=dict(sorties=len(group),rows=len(z),sources=int(z.src.nunique()),base=group.simple_err.mean(),rich=group.rich_err.mean(),availability_only=group.available_err.mean(),full=group.full_err.mean(),improvement_vs_rich=group.rich_err.mean()-group.full_err.mean())
                if binary:metrics.update(positives=int(z[k].sum()),actual=z[k].mean(),pred=z.prediction.mean(),full_pred=z.full_pred.mean(),persistence_brier=z.groupby('id')[k].mean().mean())
                else:metrics.update(persistence_mae=z.dv.abs().groupby(z.id).mean().mean())
                result.setdefault(name,{})[key]=metrics
    return result
out['later_days']=estimate(df,~df.test,df.test)
# Cross-account test without source ID, mode code, date or location as features.
out['leave_source_out']={}
for src in sorted(df.src.unique()):
    print('micro held source',src,file=sys.stderr,flush=True)
    z=df.src==src
    out['leave_source_out'][str(src)]=estimate(df,~z,z)
out['landmarks']={}
for name,e in [('manual1',ev[ev.label==1]),('auto4',ev[ev.label==4])]:
    f=e.groupby('id')[['pre2','pre1','center','post1','switch_s']].median()
    out['landmarks'][name]=dict(events=len(e),sorties=len(f),switch_matches=int(e.switch_s.notna().sum()),switch_at_or_before=float((e.switch_s.dropna()<=0).mean()),median_of_flight_medians=f.median().to_dict())
print(json.dumps(out,ensure_ascii=False,allow_nan=False,default=float))
