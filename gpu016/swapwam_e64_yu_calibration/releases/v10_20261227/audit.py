"""Read-only check of sanitized summaries and 10 Hz simulation outputs."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
for line in (D/'SHA256SUMS').read_text().splitlines():
    h,f=line.split('  ',1)
    assert hashlib.sha256((D/f).read_bytes()).hexdigest()==h,f
P=D/'v10/physics'
exec((D/'v8/physics/interval.py').read_text())
z=pd.read_csv(P/'cases.csv')
pts=pd.read_csv(P/'points.csv')
levels=pd.read_csv(P/'tension.csv').set_index('rid')
hist=pd.read_csv(P/'history.csv')
assert len(z)==64 and len(pts)==64*81 and z.rid.nunique()==16
power=[]
def match(a,b):np.testing.assert_allclose(a,b,atol=1.e-7,rtol=1.e-8)
def crossing(progress,t,target):
    i=np.flatnonzero((progress[:-1]<target)&(progress[1:]>=target))[0]
    return np.interp(target,progress[i:i+2],t[i:i+2])
for rid,b in z.groupby('rid'):
    a=b.set_index('version')
    h=hist.loc[hist.rid==rid].sort_values('p')
    assert len(h)==9 and h.lag_s.min()>0
    for tag,factor in [('baseline',None),('prior',1.),('slow',.92),('fast',1.08)]:
        y=a.loc[tag]
        q=P/tag/rid
        sim=pd.read_csv(q/'sim.csv.gz')
        c=json.loads((q/'params.json').read_text())
        assert c['dt']==.002 and c['success']
        u=sim[sim.phase=='CLIMB_CRUISE_TO_A']
        if factor is None:
            base=sim.iloc[:u.index[0]]; cfg=c
        else:
            assert {k:v for k,v in cfg.items() if k!='loaded_speed'}=={k:v for k,v in c.items() if k!='loaded_speed'}
            match(c['loaded_speed'],np.clip(h.speed*factor,4,c['caps']['loaded']))
            assert sim.iloc[:u.index[0]].equals(base)
        u=u.iloc[1:-1]
        assert (u.command<=u.limit+.0001).all() and (u.guard<=u.z_target+.0001).all()
        j,k=load_interval(sim.cable_tension_N.to_numpy()/9.81,*levels.loc[rid,['level_hi','level_lo']])
        s=sim.loc[j:k]
        t=s.t_s.to_numpy()
        g=pts[(pts.rid==rid)&(pts.version==tag)].sort_values('p')
        match(g.p,np.linspace(.1,.9,81))
        tt=np.array([crossing(1-s.x.to_numpy()/c['d_m'],t,target) for target in g.p])
        for col in ('y','rel_h_m','vxy','energy_wh'):
            match(g[col],np.interp(tt,t,s[col]))
        match([y['dt'],y.pp,y.travel,y['tail'],y.all_wh,y.all_s,y.mid_wh],[t[-1]-t[0],sim.soc_pct[j]-sim.soc_pct[k],tt[-1]-tt[0],t[-1]-tt[-1],sim.energy_wh.iloc[-1],sim.t_s.iloc[-1],g.energy_wh.iloc[-1]-g.energy_wh.iloc[0]])
        match([y.dt_err,y.pp_err,y.travel_err,y.err3d,y.abs_v],[abs(y['dt']-y.real_s),abs(y.pp-y.real_pp),abs(y.travel-y.real_travel),np.hypot(g.y-g.y_real,g.rel_h_m-g.rel_h_m_real).mean(),abs(g.vxy-g.vxy_real).mean()])
        power.append(abs(100*(np.diff(np.r_[0.,sim.t_s])@sim.power_kw/3.6/y.all_wh-1)))
    d=pd.read_csv(P/'decomposition.csv').set_index('rid').loc[rid]
    match(d.delta_total_Wh,a.at['fast','all_wh']-a.at['prior','all_wh'])
    match(d.time_component_Wh+d.power_component_Wh,a.at['fast','mid_wh']-a.at['prior','mid_wh'])
assert max(power)<.093
for row in pd.read_csv(P/'paired.csv').itertuples():
    g=z[z.route==row.route].pivot(index='rid',columns='version',values=row.metric)
    x,y=row.comparison.split('-');delta=g[x]-g[y]
    match([row.delta,row.pct,row.less],[delta.mean(),100*delta.mean()/g[y].mean(),(delta<0).sum()])
print('PASS 64 replays, power error max %.6f%%, paired energy and trajectory scores'%max(power),flush=True)
S=D/'v10/speed'
m=pd.read_csv(S/'pairs.csv')
s=pd.read_csv(S/'summary.csv')
for row in s.itertuples():
    x=m[(m.day==row.day)&(m.phase==row.phase)&(m.gap==row.gap)]
    if row.n==0:continue
    assert len(x)==row.n
    match(x.time_part+x.rate_part,x['drop'])
    for col in ('seconds','drop','full','time_part','rate_part'):
        match(getattr(row,col),x[col].mean())
A=D/'v10/rare'
m=pd.read_csv(A/'audit.csv')
for row in pd.read_csv(A/'scores.csv').itertuples():
    x=m[(m.route==row.route)&(m['mode']==row.mode)]
    assert len(x)==row.n and x.idx.is_unique
    pred=x[row.point]
    match([row.mae,row.p90,row.miss,row.fp],[abs(pred-x.real).mean(),abs(pred-x.real).quantile(.9),((pred>=20)&(x.real<20)).sum(),((pred<20)&(x.real>=20)).sum()])
print('PASS measured speed pairs, end-of-sortie errors and low-charge counts',flush=True)
