"""Telemetry-conditioned tracking, not a forecast. No endpoint in the mass estimator."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import mujoco
from inventory import OUT, DB, index, json, N_WORKERS, series
from response import SpreadV2
from core.uav_mjcf_builder import update_payload_mass_in_mj

def estimate(t,q,scale,initial):
    # Window starts after 15 scale frames with the spreader off.
    dt=np.diff(t,prepend=t[0])
    if np.any((dt[1:]<.09)|(dt[1:]>.11)) or not np.isfinite(q).all() or np.min(q)<0:
        raise ValueError('clock/flow')
    return np.maximum(initial-np.cumsum(q*dt*scale),0.)

def tracking(task):
    rid,r=task
    g=pd.read_parquet(DB/r.parquet_shard,filters=[('rid','=',rid)])
    t,on,q,h=series(g)
    t=t[14:]; q=q[14:]; h=h[14:]; g=g.iloc[14:]
    scale=json.loads((OUT/'folds.json').read_text())[f'{r.drone_type}_{r.fold}']['scale']
    rem=estimate(t,q,scale,r.start); base=estimate(t,q,1.1322,r.start)
    p=g[['local_x_m','local_y_m','rel_h_m']].to_numpy(float)
    v=g[['vy','vx','vup']].to_numpy(float)
    valid_z=np.isfinite(p[:,2])
    if not valid_z.any():raise ValueError('missing z')
    # Missing height samples propagate vertical velocity forward. Only score z where observed.
    first=np.flatnonzero(valid_z)[0]
    for j in range(first-1,-1,-1): p[j,2]=p[j+1,2]-v[j+1,2]*.1
    for j in range(first+1,len(t)):
        if not valid_z[j]: p[j,2]=p[j-1,2]+v[j-1,2]*.1
    assert np.isfinite(p).all() and np.isfinite(v).all()
    # Translate the entire path above the contact plane; no inference of AGL or ground hits.
    p[:,2]+=max(0.,3.-p[:,2].min())
    rpm=g.spread_rate.fillna(0).to_numpy(float)
    env=SpreadV2(backend='mujoco',airframe=r.drone_type,init_payload_kg=r.start)
    env.reset(seed=42)
    m,d=env.mj_model,env.mj_data
    d.qpos[:3]=p[0]; d.qvel[:3]=v[0]; mujoco.mj_forward(m,d)
    log=[]
    for i in range(1,len(t)):
        update_payload_mass_in_mj(m,d,env._payload_body_id,rem[i-1])
        mass=env.airframe_spec['empty_kg']+max(.05,rem[i-1])+.8
        acc=np.clip((v[i]-v[i-1])/(t[i]-t[i-1]),-5.,5.)
        for k in range(50):
            z=k/50
            f,tau=env.controller.compute_control(d.qpos[:3],d.qpos[3:7],d.qvel[:3],d.qvel[3:6],
                    p[i-1]+z*(p[i]-p[i-1]),v[i-1]+z*(v[i]-v[i-1]),acc_des=acc,yaw_des=0.,m_total_kg=mass)
            d.ctrl[0]=f;d.ctrl[1:4]=tau;d.ctrl[4]=rpm[i-1]*np.pi/30
            mujoco.mj_step(m,d)
        log.append((t[i],np.linalg.norm(v[i,:2]),np.linalg.norm(d.qvel[:2]),np.linalg.norm(d.qpos[:3]-p[i]) if valid_z[i] else np.nan,
                    rpm[i],q[i],h[i],base[i],rem[i],f))
    assert abs(d.time-(len(t)-1)/10)<1e-6
    df=pd.DataFrame(log,columns='t_s actual_speed sim_speed error_m rpm q_proxy scale_kg fixed_kg oof_kg thrust_end_N'.split())
    df.to_csv(OUT/('trace_'+r.fid+'.csv.gz'),index=False)
    return dict(fid=r.fid,model=r.drone_type,account=r.account,fold=r.fold,seconds=d.time,frames=len(t),scale=scale,
                valid_z_frac=valid_z.mean(),position_rmse=np.sqrt(np.mean(df.error_m**2)),speed_mae=abs(df.actual_speed-df.sim_speed).mean(),
                fixed_mae=abs(df.scale_kg-df.fixed_kg).mean(),oof_mae=abs(df.scale_kg-df.oof_kg).mean(),
                reference_vxy_mae=np.abs(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)*10-df.actual_speed).mean())
if __name__=='__main__':
    a=index()
    b=pd.read_csv(OUT/'flight_mass.csv',dtype={'fid':str,'account':str}).set_index('fid')
    d=a.join(b[['start','n']],on='fid')
    d=d[d.drone_type.isin(['T100S','T70P']) & d.gps_cross_qc_pass & d.n.between(600,1350) & d.start.between(10,85)]
    d=d.sort_values('fid').drop_duplicates(['drone_type','account']).groupby(['drone_type','fold']).head(2)
    output=[]
    with ProcessPoolExecutor(N_WORKERS) as pool:
        for x in pool.map(tracking,d.iterrows()):
            output.append(x);print(x,flush=True)
    df=pd.DataFrame(output)
    df.to_csv(OUT/'tracking.csv',index=False)
    print(df.groupby('model').mean(numeric_only=True).to_string())
