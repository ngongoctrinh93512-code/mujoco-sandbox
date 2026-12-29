from pathlib import Path
import numpy as np,pandas as pd, json,sys,hashlib,math,dataclasses
from scipy.ndimage import distance_transform_edt
base=Path('/data/agri_mujoco_sim/spread_v3')
sys.path.insert(0,str(base))
import step4b_workday_counterfactuals as lib
from physics_v3 import SpreadMuJoCoV3
source=Path(lib.__file__).read_text()
def section(a,b):
    import textwrap
    return textwrap.dedent(source[source.index(a):source.index(b,source.index(a))])
# Reuse four policy definitions and the waypoint controller verbatim.
params=compile(section("    if policy_name == 'Auto_WholeBlock':","    wps = generate_field"),'step4b_params','exec')
controller=compile(section('        ux, uy = dx /','        st = sim.step_control('),'step4b_controller','exec')
names=['Auto_WholeBlock','Manual_TightLow','V3_VarDisc_Predictive','V3_Subfield_Buffered','cross','pilot']
idx=int(sys.argv[1]); policy_name=names[idx];stock=idx<4
target_dose_kg_per_mu=16.1
cell_m=.5; bounds_enu=(-30,110,-30,90)
xmin,xmax,ymin,ymax=bounds_enu
X,Y=np.meshgrid(np.arange(xmin+.25,xmax,.5),np.arange(ymin+.25,ymax,.5))
main_mask=((X>=0)&(X<80)&(Y>=0)&(Y<60)).astype('uint8')
scene_class=main_mask.copy()
scene_class[(main_mask==1)&(np.abs(X[:,:,None]-[20,40,60]).min(2)<.5)]=2
ny,nx=X.shape
dist_to_noncrop_m=distance_transform_edt(scene_class==1).astype(np.float32)*cell_m
dist_to_bund_m=distance_transform_edt(scene_class!=2).astype(np.float32)*cell_m
dep=np.zeros_like(X)
assert (scene_class==1).sum()*.25==4620
if stock:
    exec(params)
    wps=lib.generate_field_lawnmower(main_mask,bounds_enu,cell_m,swath_m,margin_m=1.2)
    pos=(wps[0][0],wps[0][1],h_nom);vel=(0,0,0);yaw=0
    wp_i=0
else:
    ref=pd.read_csv(policy_name+'.csv')
    mode='manual' if idx==5 else 'auto'
    v_nom=4.;h_nom=float(ref.height_m.iloc[0]);disc_nom=1000.
    pos=(ref.x_m.iloc[0],ref.y_m.iloc[0],h_nom)
    yaw=math.atan2(ref.ey.iloc[0],ref.ex.iloc[0]);vel=(2*np.cos(yaw),2*np.sin(yaw),0.)
    wps=[];period=0;last_pitch=ref.pitch_m.iloc[0]
    # Midpoint tie for short pulses: alternate 200/300 ms on successive 250 ms cuts.
    gates=ref.gate.values.reshape(-1,2).mean(1)
    ties=np.where(gates==.5)[0]
    gates[ties]=(np.arange(len(ties))%2)
    assert abs(gates.sum()*.1-ref.gate.sum()*.05)<.051
sim=SpreadMuJoCoV3(airframe='T70P',mode=mode,init_payload_kg=70.,init_soc_pct=98.,wind_speed_ms=0.,wind_dir_deg=0.,gust_amp_ms=0.,parcels_per_step=2400,seed=42)
sim.reset(pos_xyz=pos,vel_xyz=vel,yaw_rad=yaw,init_payload_kg=70.,init_soc_pct=98.,seed=42)
sim.wind.query_field_vectorized=lambda pts_xyz,*a,**kw:np.zeros_like(pts_xyz)
k_aug=sim.feed_cfg.k_auger_kg_s_per_rpm
if stock: manual_auger_rpm=target_dose_kg_per_mu/666.66667*swath_m*v_nom/k_aug
rows=[]; added=0.;topping=0;finish=False;tail=0
for step in range(9000):
    cur=sim.mj_data.qpos[:3].copy();cur_v=sim.mj_data.qvel[:3].copy()
    if stock:
        while wp_i<len(wps):
            tx,ty,seg_on=wps[wp_i]
            dx,dy=tx-cur[0],ty-cur[1];dist_xy=math.hypot(dx,dy)
            if dist_xy>=1.8:break
            wp_i+=1
        finish=wp_i>=len(wps)
        if not finish:
            exec(controller)
            yaw=math.atan2(uy,ux);line=wp_i//2+1
    else:
        finish=step>=len(gates)
        if not finish:
            r=ref.iloc[step*2];n=ref.iloc[min(len(ref)-1,step*2+2)]
            if r.pitch_m>0:last_pitch=r.pitch_m
            swath_m=last_pitch;h_cmd=h_nom;disc_cmd=disc_nom;dose_cmd=target_dose_kg_per_mu
            seg_on=not r.turning;gate_on=bool(gates[step]);line=int(r.pass_no)
            yaw=math.atan2(n.ey,n.ex)
            p_des=np.array([n.x_m,n.y_m,h_nom]);v_step=np.array([n.ex*n.v_mps,n.ey*n.v_mps,0.])
            auger_cmd=dose_cmd/666.66667*swath_m*v_nom/k_aug if mode=='manual' else None
    if finish:
        if tail>12 and sim.cloud.n_airborne==0 and sim.feed.flow_kg_s==0:break
        if tail==0: endtime=step*.1
        tail+=1;seg_on=gate_on=False;p_des=cur.copy();v_step=np.zeros(3);disc_cmd=0.;auger_cmd=None;dose_cmd=0.;h_cmd=cur[2]
    refill=0.
    if sim.feed.remain_kg<2 and not finish:
        # Continuous bookkeeping: add inventory without deleting granules in flight.
        refill=70.-sim.feed.remain_kg;sim.feed.remain_kg+=refill;sim.feed_cfg.init_mass_kg+=refill
        added+=refill;topping+=1
    st=sim.step_control(pos_des=p_des,vel_des=v_step,yaw_des=yaw,gate_on=gate_on,disc_rpm_cmd=disc_cmd,auger_rpm_cmd=auger_cmd,dose_kg_per_mu=dose_cmd,swath_m=swath_m,emit_particles=True)
    xy=st['landed_xy'];lm=st['landed_m']
    if len(lm):
        ix=np.floor((xy[:,0]-xmin)/cell_m).astype(int);iy=np.floor((xy[:,1]-ymin)/cell_m).astype(int)
        assert min(ix)>=0 and min(iy)>=0 and max(ix)<nx and max(iy)<ny
        np.add.at(dep,(iy,ix),lm)
    rows.append([step/10,*cur,np.linalg.norm(cur_v[:2]),line,int(seg_on),int(gate_on),swath_m,h_cmd,np.linalg.norm(v_step[:2]),disc_cmd,dose_cmd,st['disc_rpm'],st['auger_rpm'],st['flow_kg_s']*60,st['discharged_step_kg'],st['discharged_kg'],refill,st['remain_kg'],st['mass_conservation_err_kg'],int(finish),st['soc_pct'],st['tilt_deg']])
    if step%500==0:print(policy_name,step,line,cur,flush=True)
assert finish and sim.cloud.n_airborne==0 and sim.feed.flow_kg_s==0
df=pd.DataFrame(rows,columns='t_s x_m y_m height_m speed_mps line work_leg gate pitch_m height_cmd_m speed_step_mps disc_set_rpm dose_cmd_kg_mu disc_rpm auger_rpm flow_kg_min dm_kg emitted_kg refill_kg remain_kg mass_error_kg tail soc_pct tilt_deg'.split())
df['event']=df.gate.diff().fillna(df.gate).astype(int)
assert df.event.sum()==0
out=Path(str(idx))
df.to_csv(str(idx)+'.csv',index=False,float_format='%.8f')
np.save(str(idx)+'.npy',dep)
dm=df.dm_kg.sum();assert abs(dep.sum()-dm)<.0001
a,b,c=[float(dep[scene_class==k].sum()) for k in (0,1,2)]
z=dep[scene_class==1]/.25*666.66667/16.1
stats=dict(policy=policy_name,passes=line,opens=int((df.event>0).sum()),time_s=round(endtime,1),gate_s=round(df.gate.sum()*.1,1),distance_m=float(df[df['tail']==0].speed_mps.sum()*.1),output_kg=dm,crop_kg=b,bund_kg=c,outside_kg=a,bund_pct=c/dm*100,crop_pct=b/dm*100,ok_pct=((z>=.8)&(z<=1.2)).mean()*100,under50_pct=(z<.5).mean()*100,under20_pct=(z<.2).mean()*100,cv=z.std()/z.mean(),mean_kg_mu=z.mean()*16.1,refills=topping,error_kg=abs(dm-dep.sum()),min_soc=df.soc_pct.min())
meta=dict(stats=stats,waypoints=wps,source_sha256={f:hashlib.sha256((base/f).read_bytes()).hexdigest() for f in ['physics_v3.py','step4b_workday_counterfactuals.py','out/actuator_params_v3.json','../fertilizer/ballistic_kernel.py']},feed={**dataclasses.asdict(sim.feed_cfg),'init_mass_kg':70.})
Path(str(idx)+'.json').write_text(json.dumps(meta,indent=2,default=float))
print(stats,flush=True)
