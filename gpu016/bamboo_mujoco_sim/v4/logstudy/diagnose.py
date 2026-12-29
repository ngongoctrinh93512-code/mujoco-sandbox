import pandas as pd,numpy as np,json
from pathlib import Path
rows=[]
def buckets(t,v,z):
 dt=np.diff(t,append=t[-1]);d=np.where(dt<=.5,dt,0.)
 assert min(dt)>=0
 a=dict(duration=t[-1],horiz_low=d[v<1].sum(),near_static=d[(v<1)&(abs(z)<.5)].sum(),
    vertical=d[(v<1)&(abs(z)>=.5)].sum(),moving=d[v>=1].sum(),gaps=dt[dt>.5].sum(),integral_xy=(v*d).sum(),integral_abs_z=(abs(z)*d).sum(),
    asc_p95=np.quantile(z,.95),desc_p05=np.quantile(z,.05),p95_xy=np.quantile(v,.95))
 for th in [.5,1.5,2.]:
    a['slow'+str(th)]=d[v<th].sum()
 return a
q=pd.read_csv('quality.csv').set_index('code')
for c,r in q.iterrows():
 if c=='ref':continue
 f=Path('align/runs')/c
 if not (f/'engine.json').exists():continue
 j=json.loads((f/'engine.json').read_text())
 if not j['dynamics_complete']:continue
 a=pd.read_csv('observed/'+c+'.csv')
 b=np.load(f/'telemetry.npz')
 p=b['uav_vel']
 obs=buckets(a.t_s.values,a.speed_ms.values,a.vz_ms.values)
 sim=buckets(b['t'],np.linalg.norm(p[:,:2],axis=1),p[:,2])
 row=dict(code=c,model=r.model,sim_energy=j['total_energy_Wh'],obs_vi_proxy=r.vi_Wh,
          sim_peak_rel=np.max(b['uav_pos'][:,2])-b['uav_pos'][0,2],obs_peak_rel=a.height_m.max(),
          sim_low_rel=np.min(b['uav_pos'][:,2])-b['uav_pos'][0,2],obs_low_rel=a.height_m.min())
 for k in obs:row.update({'obs_'+k:obs[k],'sim_'+k:sim[k],'missing_'+k:obs[k]-sim[k]})
 rows.append(row)
x=pd.DataFrame(rows)
x.to_csv('diagnosis.csv',index=False,float_format='%.4f')
print('total timings',len(x))
print(x.groupby('model')[[c for c in x if c.startswith('missing_') and 'p95' not in c and 'p05' not in c]].sum().round(1).T)
print(x.groupby('model')[[c for c in x if c.startswith(('sim_','obs_'))]].median().round(2).T)
