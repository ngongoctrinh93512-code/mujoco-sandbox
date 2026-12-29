
"""Use only approved local 10 Hz table, freeze reference days, preserve no-delivery records separately."""
from pathlib import Path
import sys,hashlib,json
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent;R=D.parents[1]
days={'short':('2026-12-07','2026-12-08'),'long':('2026-12-22','2026-12-25')}
fit_days=[x[0] for x in days.values()]
test_days=[x[1] for x in days.values()]
def eq(x,y,tol=.0005):assert np.allclose(x,y,atol=tol,rtol=0.,equal_nan=True),(x,y)
def H(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def U(s):return 18*s+2.4*np.maximum(s-55,0.)
def soc(e):return np.maximum(0,np.where(e<=990,e/18.,55+(e-990.)/20.4))
def save(x,k):
    d=pd.DataFrame(x);d.to_csv(D/(k+'.csv'),index=False,float_format='%.9f')
    return d
def ledger():
    assert __debug__ and H(D/'protocol.md')==(D/'protocol.sha').read_text().split()[0]
    src=R/'inputs/yu.parquet'
    assert H(src)==json.loads((R/'E68/independent/approved_source.json').read_text())['sha256']
    f=pd.read_csv(R/'E64/battery/sorties.csv')
    term=pd.read_csv(R/'E64/v4/decisions/truth.csv').query('phase=="terminal"')
    f=f.merge(term[['rid','category']],validate='1:1',on='rid')
    p=pd.read_csv(R/'E64/battery/stages.csv')
    obs=pd.read_csv(R/'E73/event_windows.csv')
    raw=pd.read_parquet(src,columns=['work_date','rid','t_s','soc_pct','load_kg','vxy','vup'],filters=[('work_date','in',fit_days+test_days)],use_threads=False).sort_values(['rid','t_s'])
    assert len(raw)==899946 and raw.rid.nunique()==201 and len(f)==197
    groups=raw.groupby('rid')
    none=raw[~raw.rid.isin(f.rid)].groupby(['rid','work_date']).soc_pct.agg(['first','last','size']).reset_index()
    save(none,'unassigned')
    assert len(none)==4
    assert len(obs)==175 and obs.overlap.sum()==0
    blocks=[];rows=[]
    for r in f.itertuples():
        rid=r.rid;g=groups.get_group(rid)
        ts,s,m=g[['t_s','soc_pct','load_kg']].to_numpy(float).T
        eq(np.diff(ts),.1);eq([s[0],s[-1],ts[-1]],[r.s0,r.s1,r.duration])
        a=0;seen=set()
        for j in p[p.rid.eq(rid)].sort_values('elapsed').itertuples():
            b=int(round(j.elapsed*10))
            eq([ts[b]-ts[a],s[a],s[b]],[j.sec,j.s0,j.soc])
            if j.phase=='loaded':
                a=b;continue
            branch=j.phase=='land' and r.category=='departed_no_delivery'
            ev=obs[obs.rid.eq(rid)&obs.start.ge(ts[a]-.001)&obs.end.le(ts[b]+.001)].sort_values('start')
            pickup=ev.region.eq('pickup').any();drop=ev.region.eq('drop').any()
            kind='exit' if branch else ('mixed' if pickup and drop else 'pickup' if pickup else 'drop' if drop else 'normal')
            total_t=total_w=0.;prev=a
            for w in ev.itertuples():
                lo,hi=int(round(w.start*10)),int(round(w.end*10))
                assert a<=prev<=lo<hi<=b and w.Index not in seen
                seen.add(w.Index);prev=hi
                eq([s[lo]-s[hi],(hi-lo)/10,.1*sum(m[lo:hi]>=40)],[w.pp,w.seconds,w.high])
                cost=U(s[lo])-U(s[hi]);total_t+=w.seconds;total_w+=cost
                rows.append(dict(rid=rid,day=r.day,stage=j.phase,region=w.region,lap=j.lap,seconds=w.seconds,pp=w.pp,wh=cost,start=w.start,end=w.end,in_exit=branch))
            full=U(s[a])-U(s[b])
            blocks.append(dict(rid=rid,day=r.day,route=r.route,stage=j.phase,lap=j.lap,kind=kind,nwin=len(ev),start=ts[a],stop=ts[b],total_s=(b-a)/10,total_wh=full,gross_s=(b-a)/10 if branch else total_t,gross_wh=full if branch else total_w,window_s=total_t,window_wh=total_w))
            a=b
        assert len(seen)==len(obs[obs.rid.eq(rid)]) and a==len(ts)-1
    events=save(rows,'window_audit');assert len(events)==174
    q=pd.DataFrame(blocks)
    assert len(q)==f.n.sum()+len(f)
    normal=q[q.kind.eq('normal')&q.day.isin(fit_days)].groupby(['route','stage'])[['total_s','total_wh']].median().add_prefix('ref_').reset_index()
    save(normal,'references')
    q=q.merge(normal,on=['route','stage'],validate='m:1')
    for v in ['s','wh']:
        q['extra_'+v]=np.maximum(0,np.minimum(q['gross_'+v],q['total_'+v]-q['ref_total_'+v]))
        assert q.loc[q.kind=='normal','extra_'+v].eq(0).all()
    q['has_exit']=q.kind.eq('exit').astype(int)
    q['has_drop']=q.kind.isin(['drop','mixed']).astype(int)
    q['has_pickup']=q.kind.isin(['pickup','mixed']).astype(int)
    for kind in ('exit','drop','pickup','mixed'):
        q[kind+'_wh']=q.extra_wh*q.kind.eq(kind)
        q[kind+'_s']=q.extra_s*q.kind.eq(kind)
    save(q,'phase_costs')
    cols=['extra_s','extra_wh','gross_s','gross_wh','has_exit','has_drop','has_pickup','exit_s','exit_wh','drop_s','drop_wh','pickup_s','pickup_wh','mixed_s','mixed_wh','nwin','window_s','window_wh']
    ff=f[['rid','day','route','s0','s1','n','duration','category']].merge(q.groupby('rid')[cols].sum(),left_on='rid',right_index=True,validate='1:1')
    eq(ff.exit_wh+ff.drop_wh+ff.pickup_wh+ff.mixed_wh,ff.extra_wh)
    save(ff,'targets')
    hist=ff[ff.day.isin(fit_days)].copy()
    hist=hist[['rid','day','route','s0','n']+cols]
    assert len(hist)==101
    save(hist,'bank')
    print(normal.round(1).to_string(index=False))
    a=q.groupby(['day','kind']).agg(n=('rid','size'),flights=('rid','nunique'),windows=('nwin','sum'),net_s=('extra_s','sum'),net_wh=('extra_wh','sum'),gross_s=('gross_s','sum'),gross_wh=('gross_wh','sum'))
    print(save(a.reset_index(),'events').round(2).to_string(index=False))
    print('No deliveries',none.groupby('work_date').size().to_dict())
    print('Confirmed',len(events),'event windows;',len(ff),'donors + tests.')
if __name__=='__main__':ledger()

