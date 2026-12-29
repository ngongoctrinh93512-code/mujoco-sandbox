from pathlib import Path
import os, numpy as np,pandas as pd,pyarrow.parquet as pq
from channel import *
os.chdir(Path(__file__).resolve().parent)
R=128
def prep(day,d):
    same=d.rid.eq(d.rid.shift(1)).to_numpy()
    tm=np.rint(d.t_s.to_numpy(dtype=float)*10).astype(int)
    dt=np.where(same,tm-np.roll(tm,1),2)
    assert dt.min()>0
    valid=((d.f14_agl_src==6)&d.f12_raw_agl_m.between(.1,59.3)).to_numpy()
    move=(d.vxy>=2).to_numpy()
    for kind,mask in [('all',np.ones(len(d),bool)),('valid',valid)]:
        z=d[mask]
        ticks=np.rint(z.t_s.to_numpy(dtype=float)*10).astype(int)
        gap=np.diff(ticks)[z.rid.eq(z.rid.shift(1)).to_numpy()[1:]]
        intervals.append(dict(day=day,kind=kind,frames=len(z),gaps=len(gap),p50=np.median(gap)/10,p99=np.quantile(gap,.99)/10,max_s=gap.max()/10,tenth=(gap==1).sum(),fifth=(gap==2).sum(),other=(gap>2).sum()))
    g=d[move].copy()
    g['miss']=~valid[move]
    g['entry']=~(same & np.roll(move,1))[move]
    g['dt']=np.roll(dt,-1)[move]
    g['cell']=key(g.rel_h_m,g.vxy,g.vup)
    g['state']=np.where(g.entry,2,g.miss.shift(1,fill_value=False).astype(int))
    assert np.isfinite(g[['rel_h_m','vxy','vup']]).all().all() and g.entry.iloc[0]
    for (source,miss),v in g.groupby(['f14_agl_src','miss']):
        sources.append(dict(day=day,source=source,missing=miss,n=len(v)))
    return g
def duration(g,b):
    # Count only within-moving portions; end at the next native timestamp.
    entry=g.entry.to_numpy()
    start=np.flatnonzero(b & (entry|~np.roll(b,1)))
    end=np.flatnonzero(b & np.roll(entry|~b,-1))+1
    t=np.r_[0,np.cumsum(g.dt)]
    assert len(start)==len(end)
    return (t[end]-t[start])/10.
def calc(g,b):
    length=duration(g,b)
    return dict(rate=b.mean(),runs=len(length),ge10=(length>=10.).sum(),ge10_share=length[length>=10].sum()/(g.dt.sum()/10),p50=np.median(length) if len(length) else 0.,p90=np.quantile(length,.9) if len(length) else 0.,max_s=length.max(initial=0))
def count(g):
    return stats(g.state.to_numpy(),g.cell.to_numpy(),g.miss.to_numpy())
def features(g):
    return dict(rel_h_m=np.searchsorted(H,g.rel_h_m),vxy=np.searchsorted(V,g.vxy),vup=np.searchsorted(Z,g.vup),flight=pd.factorize(g.rid,sort=False)[0])
def partition(g,day,arm,pred):
    ae={}
    for b,idx in features(g).items():
        m=g.miss.to_numpy()
        total=np.bincount(idx);truth=np.bincount(idx,weights=m);fitted=np.bincount(idx,weights=pred)
        j=np.where(total>0)[0]
        ae[b+'_mae']=np.mean(abs(truth[j]-fitted[j])/total[j]) if b=='flight' else abs(truth-fitted).sum()/len(g)
        for k in j:
            bands.append(dict(day=day,arm=arm,field=b,bin=k,n=total[k],missing=int(truth[k]),actual=truth[k]/total[k],fitted=fitted[k]/total[k]))
    return ae
def eval_day(day,g,base):
    prior_days=[]
    params=[]
    for rid,group in g.groupby('rid',sort=False):
        params.append(recent(base['markov'],prior_days))
        prior_days.append(count(group))
    idx=features(g)['flight']
    cell=g.cell.to_numpy()
    entry=g.entry.to_numpy()
    opts=dict(base)
    opts['adapt']=np.array(params)
    truth=g.miss.to_numpy()
    ref=calc(g,truth)
    for arm,table in opts.items():
        rng=np.random.default_rng(20261227+int(day[-2:]))
        if table.ndim==2:table=table[None,:,:]
        probs=table[idx if len(table)>1 else np.zeros(len(idx),int),:,cell]
        b=np.zeros((len(g),R),dtype=bool)
        for i,(p0,p1,p2) in enumerate(probs):
            p=p2 if entry[i] else np.where(b[i-1],p1,p0)
            b[i]=rng.random(R)<p
        # Verify sequential single-stream interface reproduces the first vectorized stream.
        channel=MovingChannel(table[0])
        rng=np.random.default_rng(20261227+int(day[-2:]))
        for i,row in enumerate(g[['entry','rel_h_m','vxy','vup']].head(1000).itertuples(index=False)):
            if row.entry:channel.reset()
            channel.p=table[idx[i] if len(table)>1 else 0]
            assert channel.sample(row.rel_h_m,row.vxy,row.vup,rng.random(R)[0])!=b[i,0]
        a=pd.DataFrame([calc(g,z) for z in b.T])
        ae=partition(g,day,arm,b.mean(1))
        summary.append(dict(day=day,arm=arm,**ae,**a.mean().to_dict()))
        for metric,v in ref.items():
            dist.append(dict(day=day,arm=arm,metric=metric,actual=v,mean=a[metric].mean(),bias=a[metric].mean()-v,p05=a[metric].quantile(.05),p95=a[metric].quantile(.95)))
        print(day,arm,a.mean().round(5).to_dict(),flush=True)
intervals=[];sources=[];bands=[];summary=[];dist=[];days=[];models={}
def run():
    a=pq.read_table('../../inputs/yu.parquet',columns='rid work_date t_s vxy vup rel_h_m f12_raw_agl_m f14_agl_src'.split(),filters=[('work_date','>=','2026-12-01')],use_threads=False).to_pandas(use_threads=False)
    assert len(a)==899946
    q=pd.read_csv('../../inputs/start.csv')
    a=a[a.f14_agl_src>=0].merge(q,on='rid',validate='m:1').sort_values(['start_ts_ms','t_s'])
    for day,d in a.groupby('work_date'):
        periods=d.groupby('rid',sort=False).agg(begin=('start_ts_ms','first'),dur=('t_s','max'))
        assert np.all(np.diff(periods.begin)*.001>periods.dur.to_numpy()[:-1])
        g=prep(day,d)
        actual=g.miss.to_numpy()
        days.append(dict(day=day,flights=g.rid.nunique(),moving=len(g),missing=actual.sum(),**calc(g,actual)))
        partition(g,day,'actual',actual)
        if day[-2:] in ('07','22'):
            counts=count(g)
            base=dict(iid=np.full((3,N),g.miss.mean()),independent=prior(counts,False),markov=prior(counts,True))
            models[day]=base['markov']
        else:
            eval_day(day,g,base)
    for fn,v in [('intervals',intervals),('sources',sources),('bands',bands),('summary',summary),('distribution',dist),('days',days)]:
        pd.DataFrame(v).to_csv(fn+'.csv',index=False,float_format='%.8f')
    np.savez('frozen.npz',**models)
    print(pd.DataFrame(days).round(5).to_string(index=False),flush=True)
    print(pd.DataFrame(summary).round(5).to_string(index=False),flush=True)
if __name__=='__main__':run()
