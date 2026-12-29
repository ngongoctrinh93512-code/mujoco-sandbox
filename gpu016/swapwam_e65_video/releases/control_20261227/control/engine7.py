"""T100S longitudinal DEM replay on 16. Only a scratch XML path is redirected."""
import os,json,sys,time,inspect,struct
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import zhushan_env.env_gym as gym
from zhushan_env import V5BaselinePolicy, ZhushanSlingEnv
ROOT=Path('/tmp/e64v7_5d2a_phy')
def sandbox():
    # Preserve the installed source, reroute the class temporary MJCF in this process.
    import textwrap
    orig=textwrap.dedent(inspect.getsource(ZhushanSlingEnv._ensure_mujoco_model))
    assert orig.count('/tmp/zhushan_env_')==1
    new=orig.replace('/tmp/zhushan_env_',str(ROOT)+'/zhushan_env_')
    ns={}
    exec(new,vars(gym),ns)
    ZhushanSlingEnv._ensure_mujoco_model=ns['_ensure_mujoco_model']

    # Process-local simulation branch. Keep explicit low-AGL guard and the full target altitude.
    fn=textwrap.dedent(inspect.getsource(ZhushanSlingEnv._step_mujoco))
    needle="if z_gap > 6.0 and uav_agl < 18.0:"
    assert fn.count(needle)==1
    indent=fn.split(needle)[0].split("\n")[-1]
    replacement=("if self.dh_m/self.d_m > 0.2 and uav_agl >= max(h_out,18.) and z_gap > 1.2:\n"+indent+
                 "    v_xy_cb = max(v_xy_cb, min(v_cruise, self._e64_vlight_mean, v_up*self.d_m/self.dh_m)*spd_scale)\n"+indent+needle)
    # Capture V3 cop30 as the control before applying the V5 history overlay.
    exec(fn.replace(needle,replacement),vars(gym),ns)
    control=ns['_step_mujoco']
    old="z_target = (1.0 - blend) * z_corr + blend * z_hover_B"
    assert fn.count(old)==1
    # Elevation target from a previous flight, referenced to surveyed endpoint geometry.
    inputs=[
        "x_profile = float(self._ref_pos[0])",
        "x_uav = float(uav_pos[0])",
        "h_forecast = float(np.interp(x_profile + 10., self._profile_x, self._profile_h))",
        "h_now = float(np.interp(x_uav, self._profile_x, self._profile_h))",
        "h_lead = float(np.interp(x_uav + 15., self._profile_x, self._profile_h))",
        "z_corr = max(z_corr,h_forecast)",
        old]
    fn=fn.replace(old,("\n"+indent).join(inputs))
    # The previous branch's original terrain speed restrictions remain active.
    pacing=[
        "if rem_eff > 14. and h_lead > h_now + 1.:",
        "    climb_slope = (h_lead - h_now)/15.",
        "    vertical_lag = h_now - float(uav_pos[2])",
        "    available_up = max(.8, min(v_up*1.5, v_up - .45*vertical_lag))",
        "    v_xy_cb = min(v_xy_cb, max(1.5, available_up/climb_slope))",
        needle]
    replacement=replacement.replace(needle,("\n"+indent).join(pacing))
    # Historical loaded descent is a supplemental floor only. All existing guards are retained.
    anchor="z_gap = max(0.0, z_target - float(uav_pos[2]))"
    id0=fn.index('elif active_phase == "CLIMB_CRUISE_TO_A":')
    idx=fn.index(anchor,id0)
    gap=fn[:idx].split("\n")[-1]
    added=[
        "descent_s = self.d_m - float(self._ref_pos[0])",
        "descent_v = float(np.hypot(*self._ref_vel[:2]))",
        "z_hist = float(np.interp(descent_s+.50*descent_v,self._loaded_s,self._loaded_z))",
        "self._terrain_guard = z_target",
        "self._history_floor = z_hist",
        "z_target = max(z_target, z_hist)",
        anchor]
    fn=fn[:idx]+("\n"+gap).join(added)+fn[idx+len(anchor):]
    exec(fn.replace(needle,replacement),vars(gym),ns)
    return {'control':control,'history':ns['_step_mujoco']}

def replay(rid,version):
    import shutil
    start=time.monotonic()
    static=ROOT/'static'/rid
    out=ROOT/version/rid
    out.mkdir(parents=True,exist_ok=True)
    for fn in ('scene_meta.json','hfield.bin','z_grid.npy'):
        shutil.copyfile(static/fn,out/fn)
    geo=json.loads((out/'scene_meta.json').read_text())
    ref=json.loads((static/'inputs.json').read_text())
    d=ref['d_m']
    k=ref['actual_payload_kg']
    soc=ref['soc_start']
    za=geo['z_origin']+geo['pad_A'][2]
    zb=geo['z_origin']+geo['pad_B'][2]
    nx=geo['nx'];x0=geo['x_min'];span=geo['z_span']
    (out/'terrain.xml').write_text(f'<mujoco model="yu"><asset><hfield name="terrain_hfield" file="{out}/hfield.bin" size="{(nx-1)/2} 80 {span} 10"/></asset><worldbody><geom name="terrain_geom" type="hfield" hfield="terrain_hfield" pos="{x0+(nx-1)/2} 0 0" condim="3" friction="0.9 0.05 0.01"/></worldbody></mujoco>')
    print('BEGIN',rid,version,d,zb-za,k,soc,flush=True)
    env=ZhushanSlingEnv(backend='mujoco',airframe='T100S',scene_dir=out,max_laps=1,start_soc_pct=soc,wind_ms=0,wind_dir_deg=0,gust_amp_ms=0,payload_kg=k,anti_swing=True,canopy_aware_clearance=True,strict_canopy_collision=True,terminate_on_canopy_collision=False,include_radar_tension_obs=True,alt_limit_regime='t100s_120m_soft60',seed=42,radar_surface_mode='empirical_3m',canopy_safety_mode='slope_aware')
    assert 15<=k<=env.cap_kg
    print('CONFIG',env._ap_base,flush=True)
    frames=[]
    caps={'light':13.7,'loaded':13.7}
    assert version in ('control','history') and ((d<200 and zb<za) or (d>200 and zb>za))
    prof=pd.read_csv(ROOT/'prior_height.csv')
    prof=prof[prof.rid==rid].sort_values('p')
    assert len(prof)==11 and (prof.donor!=rid).all() and (prof.lag_s>0).all()
    env._profile_x=prof.p.to_numpy()*d
    env._profile_h=(za-env.scene_meta['z_origin'])+prof.donor_rel_a.to_numpy()+prof.p.to_numpy()*(zb-za-prof.donor_ground_dh.to_numpy())
    p=pd.read_csv(ROOT/'params_raw.csv')
    route='2026-12-07' if d<200 else '2026-12-22'
    params=p[p.day==route].set_index('leg').to_dict('index')
    for typ,r in params.items():
        # The long, steep downhill segment is cruise dominated. Short routes spend more time accelerating.
        caps[typ]=min(13.7,float(r['vmean'] if r['slope']<-.2 else r['v95']))
        # Require minimum margins of the installed T100S engine. Do not infer operational clearances.
        floor=14.5 if typ=='loaded' else 13.
        margin=r['zmax'] if typ=='loaded' else r['margin']
        r['h_target']=max(floor,min(margin,26.5 if typ=='loaded' else 22.))
        r['up']=float(np.clip(r['up99'],2.0,4.0))
        r['down']=float(np.clip(-r['dn01'],2.0,4.0))
    env._e64_vlight_mean=float(params['light']['vmean'])
    if version=='history':caps['loaded']=min(13.7,params['loaded']['v95'])
    print('E64 PARAMS',route,params,caps,flush=True)
    tracks=pd.read_csv(ROOT/'lateral_input.csv')
    w=tracks[tracks.rid==rid]
    assert len(w)==18 and (w.lag_s>0).all() and (w.donor!=rid).all() and w.y.abs().max()<=38
    light=[(d*row.progress,row.y) for row in w[w.leg=='light'].itertuples()]
    heavy=[(d*(1-row.progress),row.y) for row in w[w.leg=='loaded'].itertuples()]
    branch=pd.read_csv(ROOT/'loaded.csv')
    branch=branch[branch.rid==rid].sort_values('p')
    assert len(branch)==9 and (branch.lag_s>0).all() and (branch.donor!=rid).all()
    speed_pos=branch.p.to_numpy()*d
    raw_speed=branch.speed.to_numpy()
    # Normalise the speed pattern to the prior-day nominal mean, not the current flight.
    nominal=params['loaded']['vmean']
    speed_target=np.clip(raw_speed*np.mean(1./raw_speed)*nominal, 4., caps['loaded'])
    env._loaded_s=np.r_[0.,speed_pos,d]
    env._loaded_z=za-env.scene_meta['z_origin']+np.r_[max(zb-za+params['loaded']['h_target'],branch.z.iloc[0]),branch.z.to_numpy(),params['loaded']['h_target']]
    env._terrain_guard=np.nan
    env._history_floor=np.nan
    def record(f):
        if not frames:
            env._poly_to_B=gym._PolylineTracker(light,env._pad_A_pos[:2],env._pad_B_pos[:2])
            env._custom_waypoints_xyz=list(reversed(heavy))  # engine reverses on entering loaded cruise; 2D only
        if abs(f['uav_pos'][1])>80: raise ValueError('UAV outside scene width')
        key='loaded' if f['is_loaded'] else 'light'
        r=params[key]
        command=caps[key] if version=='control' or key=='light' else nominal
        wanted=np.nan
        if version=='history' and f['phase']=='CLIMB_CRUISE_TO_A':
            ahead=d-f['uav_pos'][0]+.55*np.hypot(*f['uav_vel'][:2])
            wanted=float(np.interp(ahead,speed_pos,speed_target))
            command=min(caps['loaded'],wanted)
        env.set_live_params(v_cruise_ms=command)
        env._h_out_active=params['light']['h_target']
        env._h_in_active=params['loaded']['h_target']
        env._v_up_active=r['up']
        env._v_dn_active=r['down']
        x,y,z=f['uav_pos']
        vx,vy,vz=f['uav_vel']
        frames.append(dict(t_s=f['t_s'],bundle_x=f['bundle_pos'][0],bundle_y=f['bundle_pos'][1],bundle_z=f['bundle_pos'][2],guard=env._terrain_guard,history=env._history_floor,z_target=env._cur_target_pos[2],x=x,y=y,rel_h_m=z-(za-env.scene_meta['z_origin']),vxy=np.hypot(vx,vy),vup=vz,soc_pct=f['soc_pct'],phase=f['phase'],is_loaded=f['is_loaded'],energy_wh=f['energy_wh'],power_kw=f['power_kw'],wanted=wanted,command=command,limit=caps[key],tracker_vxy=np.linalg.norm(env._ref_vel[:2]),up_cap=env._v_up_active,down_cap=env._v_dn_active,stage=env._settle_substage if f['phase']=='SETTLE_RELEASE_A' else '',eff_load_kg=env._m_eff-env._m_unloaded_kg,cable_tension_N=f['cable_tension_N']))
    try:
        result=env.run_episode(V5BaselinePolicy(),frame_cb=record,frame_cb_hz=10,telemetry_hz=1,seed=42)
        df=pd.DataFrame(frames)
        assert abs(env._model.opt.timestep-.002)<1e-8
        print('FINISH',version,rid,round(time.monotonic()-start,2),df.groupby('phase',sort=False).t_s.agg(['min','max']).to_dict('index'),env._failure_reason,flush=True)
        df.to_csv(out/'sim.csv',index=False,float_format='%.5f')
        summary=dict(version=version,rid=rid,date=ref['date'],d_m=d,dh_m=zb-za,payload_kg=k,soc_start=soc,dt=env._model.opt.timestep,actual_payload_kg=env._payload_kg,success=bool(env._success),failure=env._failure_reason,seed=42,ap=env._ap_base,caps=caps,training_day=route,height_profile=env._profile_h.tolist(),height_source=prof.donor.iloc[0],loaded_donor=branch.donor.iloc[0],loaded_z=env._loaded_z.tolist(),loaded_speed=speed_target.tolist(),params=params,light_xy=light,loaded_xy=heavy)
        (out/'summary.json').write_text(json.dumps(summary,indent=2))
    finally:
        env.close()

if __name__=='__main__':
    ZhushanSlingEnv._step_mujoco=sandbox()[sys.argv[2]]
    replay(sys.argv[1],sys.argv[2])













