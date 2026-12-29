"""Independent as-of join using only validated input epochs and raw completion times."""
import pandas as pd,numpy as np
from memory import R,D,G
def read(n):return pd.read_csv(D/(n+'.csv'))
def main():
    q=read('qc');a=read('attempts');p=read('predictions')
    assert len(q)==201 and q.n.sum()==899946 and q.live.sum()==197
    assert len(a)==847 and (a.outcome=='transport').sum()==666
    assert len(p[p.method=='last'])==661 and (p.lag>0).all()
    f=pd.read_parquet(R/'inputs/yu.parquet',columns=['rid','t_s','lon','lat'],filters=[('work_date','>=','2026-12-01')])
    g={k:y.sort_values('t_s').reset_index(drop=True)for k,y in f.groupby('rid')}
    z=pd.read_csv(R/'E73/anomaly/events.csv')
    z=z[(z.day>='2026-12')&(z.kind=='transport')].copy()
    z['key']=z.rid+'.'+z.seq.astype(str)
    e=pd.read_csv(R/'inputs/start.csv').set_index('rid').start_ts_ms
    a=a.merge(z[['key','issued']],on='key',how='left',validate='1:1')
    a['time']=a.rid.map(e)/1000+a.issued
    a['line']=a.day>='2026-12-22'
    loc=np.array([g[r.rid].loc[round(10*r.start),['lon','lat']].to_numpy(float) for r in a.itertuples()])
    options={}
    for i,r in enumerate(a.itertuples()):
        before=(a.time<e[r.rid]/1000+r.high)&(a.line==r.line)
        x,y=loc[before].T
        d=G.inv(x,y,np.full_like(x,loc[i,0]),np.full_like(y,loc[i,1]))[2]
        past=a[before].loc[d<=10].sort_values('time')
        assert len(past)==r.available
        options[r.key]=list(past.key)
    for r in p.itertuples():
        cand=options[r.key]
        assert set(r.chosen.split('|'))<=set(cand)
        if r.method=='last':assert r.latest==cand[-1]
        if r.method=='median3':assert r.chosen.split('|')==cand[-3:]
    t=read('retime')
    assert len(t)==661 and not t['clip'].any()
    for day,g in t.groupby('day'):
        print(day,len(g),int((g.aligned_xyz<g.original_xyz).sum()),int((g.aligned_speed<g.original_speed).sum()),'wins; median lag',g.delta_clock.abs().median())
    b=read('recent')
    assert b.strict.sum()>=650
    print('same load and donor',read('near_load').query('transition=="4to4"').round(3).to_string(index=False))
    print('PASS 847 attempts, 666 completed, 661 eligible, all donor choices from earlier confirmed segments within 10 m.')
if __name__=='__main__':main()
