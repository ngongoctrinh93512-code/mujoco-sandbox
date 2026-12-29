"""Held operating-day profiles. Time / SOC decomposition is descriptive, never used as input."""
from check_events import *
import hashlib
root=Path('..');src=root/'inputs/yu.parquet'
assert hashlib.sha256(src.read_bytes()).hexdigest()==get(root/'E68/independent/approved_source.json')['sha256']
u=pd.read_parquet(src,columns='rid t_s local_x_m local_y_m rel_h_m vxy vup soc_pct'.split(),filters=[('work_date','in',['2026-12-08','2026-12-25'])])
real={k:q.sort_values('t_s').reset_index(drop=True) for k,q in u.groupby('rid')}
targets=pd.read_csv(root/'E66/all96/targets.csv')
def chunks(x):
    assert len(x)>2 and np.all(np.diff(x[:,0])>=0)
    pos=x[:,1:3]-x[0,1:3];axis=pos[-1];d=np.linalg.norm(axis)
    assert d>50
    progress=pos@axis/d
    idx=[0]+[np.flatnonzero(progress>=d*k)[0] for k in [.15,.85]]+[len(x)-1]
    assert all(np.diff(idx)>0)
    for k,(i,j) in enumerate(zip(idx,idx[1:])):
        dt=x[j,0]-x[i,0];pp=x[i,6]-x[j,6]
        yield dict(t=dt,pp=pp,rate=pp/dt,v=x[i:j,4].mean(),vup=x[i:j,5].mean(),dh=x[j,3]-x[i,3],hpeak=x[i:j,3].max()-x[0,3],length=progress[j]-progress[i])
out=[]
for line,tag in [('short','damped'),('long','guided')]:
    f=pd.read_csv(('short_' if line=='short' else '')+'sorties.csv')
    for a in f[f.arm==tag].itertuples():
        p=Path(tag)/'continuous'/(a.rid+'_archive_keep')
        x=np.load(p/'trace.npz')['flight'];m=get(p/'result.json')
        spans=intervals(x,*levels.loc[a.rid,['level_hi','level_lo']].values)
        sim=np.c_[x[:,:4],np.hypot(x[:,4],x[:,5]),x[:,6:8]]
        tr=real[a.rid]['t_s local_x_m local_y_m rel_h_m vxy vup soc_pct'.split()].to_numpy(dtype=float)
        for b in targets[targets.rid==a.rid].sort_values('lap').itertuples():
            if b.lap>min(len(spans),a.delivered):break
            i,j=spans[b.lap-1];q=tr[b.hook_i:b.drop_i+1]
            assert abs(q[-1,0]-q[0,0]-b.loaded_s)<.001 and abs(q[0,6]-q[-1,6]-b.loaded_soc_pp)<.001
            for zone,o,z in zip(['start','middle','end'],chunks(q),chunks(sim[i:j+1])):
                dur=.5*(z['rate']+o['rate'])*(z['t']-o['t'])
                rate=.5*(z['t']+o['t'])*(z['rate']-o['rate'])
                assert abs(dur+rate-(z['pp']-o['pp']))<1e-6
                out.append(dict(route=line,rid=a.rid,orders=a.orders,completed=a.completed,lap=b.lap,zone=zone,dt=z['t']-o['t'],dp=z['pp']-o['pp'],duration_part=dur,rate_part=rate,**{'real_'+k:v for k,v in o.items()},**{'sim_'+k:v for k,v in z.items()}))
z=pd.DataFrame(out)
z.to_csv('loaded_pairs.csv',index=False,float_format='%.9f')
s=pd.concat([pd.read_csv('phases.csv'),pd.read_csv('short_phases.csv')])
s=s[s.arm.isin(['damped','guided'])&s.stage.eq('loaded')]
assert 3*len(s)==len(z)
res=s.merge(z.groupby(['rid','lap'])[['dp','dt']].sum().reset_index(),on=['rid','lap'],validate='1:1')
assert (abs(res.dp_x-res.dp_y)<.002).all() and (abs(res.dt_x-res.dt_y)<.002).all()
summary=[]
for name,w in [('all_scored',z),('completed',z[z.completed]),('five',z[z.orders==5]),('other',z[z.orders!=5])]:
    for (line,zone),q in w.groupby(['route','zone']):
        summary.append(dict(group=name,route=line,zone=zone,legs=len(q),flights=q.rid.nunique(),**q.iloc[:,6:].mean().to_dict()))
a=pd.DataFrame(summary);a.to_csv('loaded_summary.csv',index=False,float_format='%.9f')
print(a.query("group in ['all_scored','five']").loc[:,['group','route','zone','legs','dt','dp','duration_part','rate_part','real_t','sim_t','real_v','sim_v','real_dh','sim_dh']].round(2).to_string(index=False))

