"""Decompose changes in signed altitude bias along matched progress intervals. Offline only."""
import numpy as np,pandas as pd,json,hashlib
from pathlib import Path
R=Path('..')
src=R/'inputs/yu.parquet'
assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((R/'E68/independent/approved_source.json').read_text())['sha256']
actual=pd.read_csv(R/'E85/truth81.csv').set_index('case')
jobs=pd.read_csv(R/'E85/base/run/jobs.csv').case.tolist()
bounds=pd.read_csv(R/'E64/v7/physics/trips.csv').query('lap==1').set_index('rid')
sourced=pd.read_csv(R/'E95/cases95.csv').query('arm=="joint" and ok==1').set_index('case')
traces=sum([json.load(open('base/trace97'+h+'.json')) for h in ['14','16']],[])
sim={r['case']:np.array(r['traj']) for r in traces}
assert len(sim)==46 and set(sim)==set(actual.index)
assert all(sourced.loc[r['case'],'phys']==r['phys'] for r in traces)
a=pd.read_parquet(src,columns='rid t_s local_x_m local_y_m rel_h_m vxy vup f12_raw_agl_m f14_agl_src mode'.split(),filters=[('rid','in',list(sim))])
raw=dict(tuple(a.groupby('rid')))
rows=[];segments=[]
def crossing(x,d):
    v=np.where(x[:,1]<=d)[0];assert len(v)
    return int(v[0])
def onset(x,s):
    ok=x[:,4]<=-s
    hit=np.flatnonzero(np.convolve(ok.astype(int),np.ones(10),"valid")==10)
    if not len(hit):return np.full(5,np.nan)
    i=hit[0]
    return x[i,:]
for i in jobs:
    if i not in sim:continue
    group='late' if jobs.index(i)>=30 else 'early'
    p=raw[i].sort_values('t_s');end=actual.loc[i];tr=bounds.loc[i]
    t,x,y,z,v,u,agl,source,mode=p.iloc[:,1:].to_numpy(float).T
    assert np.allclose(t,np.arange(len(t))*.1,atol=.001)
    l,j=round(end.h*10),round(end.d*10);pts=np.c_[x,y]
    axis=pts[int(tr.drop_i)]-pts[int(tr.hook_i)];D=np.linalg.norm(axis)
    real=np.c_[t-t[l],D-(pts-pts[l])@(axis/D),z-z[j],v,u][l:j+1]
    mock=sim[i];assert np.isfinite(real).all()
    r=dict(case=i,group=group)
    for kind,w,truth in [('real',real,end),('sim',mock,sourced.loc[i])]:
        for s in [1,2,3,3.8]:
            at=onset(w,s)
            for h,k in enumerate(['t','rem','z','v','vz']):r[f'{kind}_{k}_{s}']=at[h]
        for gate in (140,20):
            b=crossing(w,gate);h=w[b,2]
            if kind=='real':assert abs(h-end['z'+str(gate)])<.001,(i,h,end['z'+str(gate)])
            else:assert abs(h-end['z'+str(gate)]-truth['z'+str(gate)+'_bias'])<.001
        r[kind+'_rise']=w[:,2].max()-w[0,2];r[kind+'_start_z']=w[0,2]
    rows.append(r)
    for start,stop in [(None,260),(260,180),(180,140),(140,100),(100,60),(60,20),(None,20),(140,20)]:
        q=dict(case=i,group=group,section=str(start or 'hook')+'-'+str(stop))
        for kind,w in [('sim',mock),('real',real)]:
            a0=0 if start is None else crossing(w,start);b=crossing(w,stop)
            assert a0<b
            dt=w[b,0]-w[a0,0];dz=w[b,2]-w[a0,2]
            for k,val in dict(t=dt,dz=dz,vz=dz/dt,v=w[a0:b,3].mean(),h0=w[a0,2],h1=w[b,2],down3=np.mean(w[a0:b,4]<=-3.8)).items():q[kind+'_'+k]=val
        q['time_component']=(q['sim_t']-q['real_t'])*(q['sim_vz']+q['real_vz'])/2
        q['rate_component']=(q['sim_vz']-q['real_vz'])*(q['sim_t']+q['real_t'])/2
        q['bias_start']=q['sim_h0']-q['real_h0'];q['bias_end']=q['sim_h1']-q['real_h1']
        assert abs(q['bias_end']-q['bias_start']-q['time_component']-q['rate_component'])<1.e-7
        segments.append(q)
d=pd.DataFrame(rows);g=pd.DataFrame(segments)
d.to_csv('onset97.csv',index=False);g.to_csv('sections97.csv',index=False)
for k,q in d.groupby('group'):
 print(k,len(q))
 for x in ('rise','start_z','t_1','rem_1','t_3','rem_3','t_3.8','rem_3.8'):
    print(x,*[round(float(q[arm+'_'+x].mean()),2)for arm in ('real','sim')])
print(g.groupby(['group','section'],sort=False)[['real_t','sim_t','real_vz','sim_vz','bias_start','time_component','rate_component','bias_end']].mean().round(2).to_string())
out=[]
for label,q in g.groupby('group'):
    for sec,s in q.groupby('section',sort=False):
        for k,x in [('dt',s.sim_t-s.real_t),('time_component',s.time_component),('rate_component',s.rate_component),('added_bias',s.bias_end-s.bias_start)]:
            v=x.to_numpy();n=len(v);rng=np.random.default_rng(97)
            lt,ht=np.quantile(rng.choice(v,(20000,n)).mean(1),[.025,.975])
            ix=(rng.integers(n,size=(20000,(n+2)//3,1))+np.arange(3)).reshape(20000,-1)[:,:n]%n
            ll,hh=np.quantile(v[ix].mean(1),[.025,.975])
            out.append(dict(group=label,section=sec,key=k,n=n,mean=v.mean(),lo=lt,hi=ht,blocklo=ll,blockhi=hh,positive=sum(v>1.e-6),negative=sum(v< -1.e-6),without575=x[~s.case.str.startswith('R575')].mean()))
pd.DataFrame(out).to_csv('summary97.csv',index=False)
