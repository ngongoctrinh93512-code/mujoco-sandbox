"""All labels below are retrospective. The reference choice has already been written by observe.py."""
from memory import R,D
import numpy as np,pandas as pd
def save(x,name):
    pd.DataFrame(x).to_csv(D/(name+'.csv'),index=False,float_format='%.6f')
def join_labels():
    ev=pd.read_csv(R/'E73/anomaly/events.csv',usecols='rid day kind seq start end issued'.split())
    ev=ev[(ev.kind=='transport')&(ev.day>='2026-12')].copy()
    ev['key']=ev.rid+'.'+ev.seq.astype(int).astype(str)
    tr=pd.read_csv(R/'telemetry/trips_checked.csv',usecols='rid lap hook_s drop_s'.split())
    tr=tr.merge(pd.read_csv(R/'E76/modes/legs.csv',usecols=['rid','lap','mid','travel']),on=['rid','lap'],validate='1:1')
    x=ev.merge(tr,on='rid')
    x['iou']=(np.minimum(x['end'],x.drop_s)-np.maximum(x.start,x.hook_s))/(np.maximum(x['end'],x.drop_s)-np.minimum(x.start,x.hook_s))
    x=x[x.iou>=.5].copy()
    assert x.key.is_unique and not x.duplicated(['rid','lap']).any()
    x['strict']=(abs(x['end']-x.drop_s)<=2.00001)&(abs(x.start-x.hook_s)<=2.00001)
    print('reference matches',len(x),x.strict.sum(),len(ev))
    return x
def aggregate(p,by):
    return p.groupby(by).agg(n=('key','size'),flights=('rid','nunique'),xyz=('xyz','mean'),xyz_median=('xyz','median'),
        xyz90=('xyz',lambda s:s.quantile(.9)),within5=('xyz',lambda s:(s<5).mean()),
        xy=('xy','mean'),h=('h','mean'),speed=('speed','mean'),climb=('climb','mean'),arrival=('arrival','mean'),
        clock_xyz=('clock_xyz','mean'),clock_speed=('clock_speed','mean')).reset_index()
def main():
    tr=join_labels()
    a=pd.read_csv(D/'attempts.csv')
    p=pd.read_csv(D/'predictions.csv')
    q=p[p.method=='last'].merge(tr[['key','lap','mid','travel','strict','hook_s','drop_s']],on='key',validate='1:1')
    q=q.merge(tr[['key','mid','travel','strict','lap']].rename(columns={'key':'latest','mid':'lastmid','travel':'lastkg','strict':'laststrict','lap':'lastlap'}),on='latest',validate='m:1')
    q['transition']=q.lastmid.astype(str)+'to'+q.mid.astype(str)
    q['stage']=np.where(q.lap.eq(1),'first','later')
    q['adjacent']=q.same_rid&(q.lap==q.lastlap+1)
    q['near_load']=abs(q.travel-q.lastkg)<=5
    q['test']=q.day.str.endswith(('08','25'))
    save(q,'recent')
    stats=[('daily',['day']),('order',['day','stage']),('mode',['day','transition'])]
    for name,keys in stats:
        o=aggregate(q,keys)
        print(name,o.round(3).to_string(index=False))
        save(o,name)
    save(aggregate(q[q.adjacent],['day','transition']),'adjacent')
    save(aggregate(q[q.near_load],['day','transition']),'near_load')
    p=p.merge(q[['key','stage','transition','test','strict','laststrict','adjacent']],on='key',validate='m:1')
    p['common']=p.groupby('key').method.transform('size').eq(6)
    h=p[p.common]
    save(aggregate(h,['day','stage','method']),'common_stage')
    save(aggregate(h,['day','transition','method']),'common_mode')
    save(aggregate(h[h.strict&h.laststrict],['day','method']),'strict')
    v=aggregate(h,['day','method'])
    print('common',v[v.day.str.endswith(('08','25'))].round(3).to_string(index=False))
    save(v,'common')
    # Paired flight-level bootstrap of differences, not independent repeated windows.
    rng=np.random.default_rng(771)
    rows=[]
    for day,g in h.groupby('day'):
        ref=g[g.method=='last'].set_index('key')
        for method,m in g.groupby('method'):
            if method=='last':continue
            m=m.set_index('key').loc[ref.index]
            for field in ['xyz','speed','arrival','clock_xyz','clock_speed']:
                if m[field].isna().all():continue
                diff=(m[field]-ref[field])
                f=diff.groupby(ref.rid).agg(['sum','size'])
                sel=rng.integers(len(f),size=(5000,len(f)))
                ratio=f['sum'].values[sel].sum(1)/f['size'].values[sel].sum(1)
                rows.append(dict(day=day,method=method,field=field,n=len(diff),delta=diff.mean(),
                    lo=np.quantile(ratio,.025),hi=np.quantile(ratio,.975),better=(diff<0).sum(),same=(diff==0).sum()))
    save(rows,'change')
    print('active offers',pd.crosstab(a.outcome,a.available.gt(0)))
if __name__=='__main__':main()
