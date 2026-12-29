"""E66 home-side adapter. All public policy inputs originate in observation(); no shared engine edits."""
import hashlib,json,tempfile,shutil,os
from pathlib import Path
from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import zhushan_env.env_gym as engine
from change import Readings,change_world
from objective import Account
from limited import LocalHistory
import topology,dock,touch_fix,rig
import optics79,observe81
ADAPT=True
CARRY=False
P=Path(__file__).resolve().parent
def verify(path,expected):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise RuntimeError('engine version mismatch')
verify(engine.__file__,'08e4d4312af138967d5e1d73ea65b45ccb9a57afd7ef112c3d5073c95b088bcd')
verify(P/'missing.py.txt','33dede40ff401fe30caba85de3219b7340e512ba866cd3e3185b2b4f972c6ad2')

def margin103(e,r,v,stage):
    t=e._t_s
    if not hasattr(e,'m103'):e.m103=0.;e.trace103=[];e.next103=0.
    if t+1e-7>=e.next103:
        amp=float(np.sqrt(r[:2]@r[:2]+(float(e._config.sling_length_m)/9.81)*(v[:2]@v[:2])))
        want=min(3.,max(0.,.6*(amp-5.)))
        e.m103=max(e.m103-.10,min(e.m103+.3,want))
        e.trace103.append([t,stage,amp,e.m103])
        e.next103=t+.1
    return e.m103

def install():
    s=(P/'missing.py.txt').read_text()
    # A persistent small local offset, faded before automatic pad handling. Local sonar floors preserved.
    def put(a,b,n=1):
        nonlocal s
        assert s.count(a)==n,a
        s=s.replace(a,b)
    put('max(z_corr,h_forecast)','max(z_corr,h_forecast+self._edit[2]*self._fade)')
    put('max(z_target, z_hist)','max(z_target, z_hist+self._edit[2]*self._fade)')
    put('carrot_xy[1], z_target','carrot_xy[1]+self._edit[1]*self._fade, z_target',2)
    put('self.dh_m','self._nominal_rise',s.count('self.dh_m'))
    put('self._next_bundle_needed = False','self._next_bundle_needed = False\n            if hasattr(self,"_hold_until"):del self._hold_until')
    # An alignment error at a persistent timeout is a failed pickup. No forced latch.
    put('if self._hook_dwell_timer >= dwell_req:', """if self._hook_dwell_timer>=dwell_req+8.:
                    self._failure_reason="alignment_timeout"
                    truncated=True
                    break
                if self._hook_dwell_timer >= dwell_req and tip_horiz<.30 and tip_dz<.50 and np.linalg.norm(hook_tip_vel)<.80:""")
    put('if self._release_dwell_timer >= release_s:',"""if self._release_dwell_timer >= release_s:
                    if self._hook_weld_id>=0:self._data.eq_active[self._hook_weld_id]=0
                    self._is_loaded=False
                    self._confirm_drop(bundle_pos,bundle_vel)
                if self._release_dwell_timer >= release_s+2. and self._stable_ticks<100:
                    self._failure_reason='delivery_unconfirmed'
                    truncated=True
                    break
                if self._release_dwell_timer >= release_s+.5 and self._stable_ticks>=100:""")
    put('self._release_dwell_timer = 0.0', 'self._release_dwell_timer = 0.0; self._stable_ticks=0',s.count('self._release_dwell_timer = 0.0'))
    # Return flight camera yaw reverses. Positive trim stays on the image left.
    put('carrot_xy[1]+self._edit[1]*self._fade','carrot_xy[1]+(1 if active_phase=="CRUISE_TO_B" else -1)*self._edit[1]*self._fade',2)
    s=touch_fix.patch(dock.patch(s))
    put('v_xy_cb, 2.6, 2.3, -v_dn', 'v_xy_cb, 2.6, (.93 if self.near else .58 if self._lap_idx==1 else .76), -v_dn')
    put('raw_hook_err_xy = bundle_attach_pos[:2] - hook_tip_pos[:2]',"""raw_hook_err_xy = bundle_attach_pos[:2] - hook_tip_pos[:2]
            if not self.approaches or self.approaches[-1][0]!=self._lap_idx:
                self.approaches.append([self._lap_idx,self._t_s,float(hook_sw.swing_deg),float(np.linalg.norm(hook_tip_vel)),float(np.linalg.norm(raw_hook_err_xy)),None,None,None,None,None])
            rec=self.approaches[-1]
            rec[5]=float(self._t_s)
            rec[6]=float(np.linalg.norm(raw_hook_err_xy))
            rec[7]=float(abs(hook_tip_pos[2]-bundle_attach_pos[2]))
            rec[8]=float(np.linalg.norm(hook_tip_vel))
            rec[9]=max(float(hook_sw.swing_deg),rec[9] or 0.)""")
    put('self._t_s += dt',"""self._t_s += dt
        if self._phase=='LIFT_OFF_B' and self._phase_t<2.:
            k=self._lap_idx
            self.peaks[k]=max(self.peaks.get(k,0.),float(self._compute_tension_N()))""")
    s=rig.patch(s,ADAPT,CARRY)
    put('        R_uav = quat_wxyz_to_rotmat(uav_quat)', '''        if active_phase=="CRUISE_TO_B":
            row=self.light_clear.setdefault(self._lap_idx,[1.e3,0.,0.,0.,0.,0.,0.])
            row[0]=min(row[0],hook_agl)
            row[1]+=dt*(hook_agl<1.)
            row[2]+=dt*(hook_agl<COLLISION_CLEARANCE_M)
            for c in self._data.contact:
                if c.efc_address>=0 and c.dist<=.001 and self._floor in c.geom and self.sling_ids.intersection(c.geom):
                    row[3]+=dt
                    row[4]=max(row[4],float(np.linalg.norm(hook_tip_vel)))
                    row[5]=max(row[5],float(np.linalg.norm(hook_tip_pos[:2]-self._pad_B_pos[:2])))
                    row[6]=self._t_s
                    break
            if hook_agl<COLLISION_CLEARANCE_M or row[3]>0.:
                self._failure_reason="return_clearance"
                terminated=True
                break
        if active_phase=="DESCEND_HOOK_B":
            ar=self.contact70.setdefault(self._lap_idx,[0.,0.,0.,1.e3,0.,0.,0.])
            ar[0]+=dt
            ar[3]=min(ar[3],hook_agl)
            if hook_agl<COLLISION_CLEARANCE_M:ar[4]+=dt
            for con in self._data.contact:
                if con.efc_address>=0 and con.dist<=.001 and self._floor in con.geom and self.sling_ids.intersection(con.geom):
                    ar[1]+=dt
                    ar[2]=max(ar[2],float(np.linalg.norm(hook_tip_vel)))
                    ar[5]=max(ar[5],float(np.linalg.norm(hook_tip_pos[:2]-self._pad_B_pos[:2])))
                    if ar[6]==0.:ar[6]=self._t_s
                    break
        if active_phase=="CLIMB_CRUISE_TO_A" and self._is_loaded:
            ar=self.heavy70.setdefault(self._lap_idx,[0.,1.e3,0.,0.])
            ar[0]+=dt
            ar[1]=min(ar[1],bundle_agl)
            if bundle_agl<1.:ar[2]+=dt
            if bundle_agl<COLLISION_CLEARANCE_M:ar[3]+=dt
        R_uav = quat_wxyz_to_rotmat(uav_quat)''')
    put('h_out = self._h_out_active','h_out = max(self._h_out_active,float(self._config.sling_length_m)+5.)')
    put('z_corr = max(z_corr,h_forecast+self._edit[2]*self._fade)', '''z_corr = max(z_corr,h_forecast+self._edit[2]*self._fade)
            # Use the known region's coarse rise and current remaining distance; no elevation lookup.
            slope_floor=self._pad_A_pos[2]+self._nominal_rise+float(self._config.sling_length_m)+6.5-.52*max(0.,rem_eff-30.)
            z_corr=max(z_corr,slope_floor)''')
    put('if self._hook_substage == "APPROACH_HOVER":', '''if self._hook_substage == "APPROACH_HOVER":
                swing_arm=hook_tip_pos[:2]-hook_top_pos[:2]
                swing_speed=hook_tip_vel[:2]-hook_top_vel[:2]
                amplitude=float(np.sqrt(swing_arm@swing_arm+(self._config.sling_length_m/9.81)*(swing_speed@swing_speed)))
                self._hook_bias_xy[:]=0.
                if self._phase_t>8. and np.linalg.norm(uav_pos[:2]-bundle_attach_pos[:2])<2.1:
                    self._hook_dwell_timer+=dt
                if self._hook_dwell_timer>=dwell_req+8. or self._phase_t>16.+dwell_req:
                    self._failure_reason="alignment_timeout"
                    truncated=True
                    break''')
    put('float(bundle_attach_pos[2]) + float(self._config.sling_length_m) + 2.0,','float(bundle_attach_pos[2]) + float(self._config.sling_length_m) + (5. if amplitude>3. else 2.),')
    put('or self._phase_t > 3.5:', 'or self._phase_t > 3.5:\n                    if amplitude<3.0 and h_err<1.5 and np.linalg.norm(uav_vel[:2])<1.:\n                        self._hook_substage="ALIGN_DWELL"')
    put('self._hook_substage = "ALIGN_DWELL"', 'self._uav_to_hook_dz=float(self._config.sling_length_m)+.4')
    put('            target_pos = np.array([carrot_xy[0], carrot_xy[1]+(1 if active_phase=="CRUISE_TO_B" else -1)*self._edit[1]*self._fade, z_target]', '''            if active_phase=="CRUISE_TO_B":
                climb_left=self._pad_A_pos[2]+self._nominal_rise+float(self._config.sling_length_m)+6.5-float(uav_pos[2])
                if climb_left>1.5:
                    pace=max(1.,max(0.,rem_eff-30.)*.98*v_up/climb_left)
                    v_xy_cb=min(v_xy_cb,pace)
            target_pos = np.array([carrot_xy[0], carrot_xy[1]+(1 if active_phase=="CRUISE_TO_B" else -1)*self._edit[1]*self._fade, z_target]''',2)
    put('z_hover_B = float(self._pad_B_pos[2]) + float(self._config.sling_length_m) + 3.0','z_hover_B = float(self._pad_B_pos[2]) + float(self._config.sling_length_m) + 6.5')
    put('                self._is_loaded = True','''                self._is_loaded = True
                    self.align_z=max(0.,float(uav_pos[2]-self._pad_B_pos[2])-self.prior_origin)
                    self.shifts.append([self._lap_idx,self._t_s,self.align_z])''')
    put('            self._terrain_guard = z_target if known else np.nan','''            u=(descent_s+.50*descent_v)/self.d_m
            if u<.1:
                b0=self._pad_B_pos[2]+self.prior_origin
                shift=self._loaded_z[1]-b0-self.initial_curve[-1]
                z_prior=b0+self.align_z+np.interp(u,[.01,.02,.03,.05,.075,.1],self.initial_curve)+max(0.,u)*10.*shift
                z_hist=max(z_hist,z_prior)
            else:
                z_hist+=self.align_z*np.clip(10.*(1.-u),0.,1.)
            self._terrain_guard = z_target if known else np.nan''')
    put('            extra_acc_trim = hook_damp_xy','''            if self._lap_idx>=2:
                hook_damp_xy=np.clip(np.array([10.*hook_sw.theta_x-5.4*hook_sw.dtheta_x,10.*hook_sw.theta_y-5.4*hook_sw.dtheta_y]),-2.5,2.5)
            log=self.heading73
            if not log or self._lap_idx!=log[-1][1] or self._t_s-log[-1][0]>=.0999:
                log.append([self._t_s,self._lap_idx,*hook_top_pos,*hook_top_vel,*hook_tip_pos,*hook_tip_vel,*bundle_attach_pos,self._hook_dwell_timer,*hook_damp_xy,hook_sw.swing_deg,self._propulsion.energy_Wh,hook_agl,int(self._hook_substage=="ALIGN_DWELL")])
            extra_acc_trim = hook_damp_xy''')
    s=observe81.patch(optics79.patch(s))
    put('            z_target = (1.0 - blend) * z_corr + blend * z_hover_B','''            z_target = (1.0 - blend) * z_corr + blend * z_hover_B
            if not self.returning and not self._is_loaded and self.obs79.sights["B"].lock is not None and blend>0.:
                z_target+=margin103(self,hook_tip_pos-hook_top_pos,hook_tip_vel-hook_top_vel,0)*blend''')
    put('                target_pos = np.array([estimate_attach[0], estimate_attach[1], z_app], dtype=np.float64)','''                z_app+=margin103(self,swing_arm,swing_speed,1)
                target_pos = np.array([estimate_attach[0], estimate_attach[1], z_app], dtype=np.float64)''')
    engine.margin103=margin103


    put('            vz_cap = min(v_up, 1.0 + 1.8 * min(1.0, self._phase_t / 1.0))','''            if not hasattr(self,'rise106'):
                self.rise106=0.;self.miss106=0.;self.tick106=-1;self.trace106=[]
            if self._sense.epoch!=self.tick106:
                self.tick106=self._sense.epoch
                below106=known and observed_range<h_in-.5
                ready106=float(uav_pos[2])>=z_lift-.50
                self.miss106=self.miss106+1 if below106 and ready106 else 0
                if self.miss106>=4:
                    needed106=max(0.,float(uav_pos[2])-z_lift+h_in+.25-observed_range)
                    self.rise106=min(6.,self.rise106+min(.30,max(0.,needed106-self.rise106)))
                self.trace106.append([self._t_s,self._phase_t,self.tick106,int(known),float(observed_range) if known else None,h_in-.5,float(uav_pos[2])-z_lift,self.miss106,self.rise106])
            if self._phase_t>=18.:
                self._failure_reason="lift_range_unconfirmed"
                truncated=True
                break
            z_lift+=self.rise106
            vz_cap = min(v_up, 1.0 + 1.8 * min(1.0, self._phase_t / 1.0), 1.0 + 1.5 * max(0.,self._phase_t - 3.0))''')
    put('if pad_bundle_agl >= 5.0 and observed_range >= h_in - 0.5 and','if known and pad_bundle_agl >= 5.0 and observed_range >= h_in - 0.5 and')

    put('            _az_climb = 0.65 if self.calibrate_cable_dynamics else 4.0','''            if self._phase_t<8. and known and z_gap>1.2 and z_hist>self._terrain_guard:
                margin110=observed_range-max(h_in,float(self._config.sling_length_m)+6.5)
                if margin110>0.:
                    blend110=min(1.,margin110/1.5)*min(1.,(8.-self._phase_t)/2.)
                    pace110=min(v_cruise*spd_scale,self._phase_t)
                    if pace110>v_xy_ca:
                        start110=v_xy_ca
                        v_xy_ca+=blend110*(pace110-v_xy_ca)
                        if not hasattr(self,'edits110'):self.edits110=[]
                        if not self.edits110 or self._t_s-self.edits110[-1][0]>=.0999:
                            self.edits110.append([self._t_s,self._phase_t,margin110,z_gap,z_hist-self._terrain_guard,start110,v_xy_ca,v_cruise*spd_scale,self._sense.epoch])
            _az_climb = 0.65 if self.calibrate_cable_dynamics else 4.0''')
    put('                z_hold = pad_A_gz + (h_in if self.near else max(h_in,self._config.sling_length_m+2.5))','''                z_hold = pad_A_gz + (h_in if self.near else max(h_in,self._config.sling_length_m+2.5))
                if not self.near and float(uav_err_xy@uav_err_xy)>=1.4**2 and self._ref_pos[2]>z_hold:
                    if not hasattr(self,'guard111'):self.guard111=[]
                    if not self.guard111 or self._t_s-self.guard111[-1][0]>=.0999:
                        self.guard111.append([self._t_s,float(np.linalg.norm(uav_err_xy)),self._ref_pos[2]-z_hold])
                    z_hold=float(self._ref_pos[2])''')
    scope={}
    exec(compile(s,'e65_guarded_physics','exec'),vars(engine),scope)
    return scope['_step_mujoco']
class Plant(engine.ZhushanSlingEnv):
    def _confirm_drop(self,xyz,vel):
        # Judge-only. Mesh/terrain must physically support the released load.
        contact=False
        for c in self._data.contact:
            i,j=c.geom
            if self._model.geom_bodyid[j]==self._bundle_body_id:i,j=j,i
            if (self._model.geom_bodyid[i]==self._bundle_body_id and
                self._model.geom_type[j]==engine.mujoco.mjtGeom.mjGEOM_HFIELD and c.dist<=.001 and c.efc_address>=0):
                contact=True
                break
        xy=float(np.linalg.norm(xyz[:2]-self._judgeA[:2]))
        speed=float(np.linalg.norm(vel))
        free=self._hook_weld_id>=0 and not self._data.eq_active[self._hook_weld_id]
        self._stable_ticks=self._stable_ticks+1 if free and contact and xy<=2.5 and speed<=.5 else 0
        self._drop_evidence=(self._t_s,xy,speed,contact,bool(free),self._stable_ticks)

    _ensure_mujoco_model=rig.builder(engine,ADAPT)
    _step_mujoco=install()
    def _corridor_altitude(self,*args,**kwargs):raise AssertionError('privileged terrain query')
PHASES=['ARMING','TAKEOFF_A','RECLIMB_A','CRUISE_TO_B','DESCEND_HOOK_B','LIFT_OFF_B','CLIMB_CRUISE_TO_A','SETTLE_RELEASE_A','LAND_A','SWAP_BATTERY']
ACTIONS=('follow','slower','faster','left','right','raise','lower_trim','restore','continue','save_continue','swap','save_swap','land')
GRID=np.arange(1,10)*.1
def space(shape):return spaces.Box(-np.inf,np.inf,shape,dtype=np.float32)
class SynchronizedReadings(Readings):
    def read(self,env,t,h):
        before=self.epoch
        super().read(env,t,h)
        if before!=self.epoch:self.xy=env._get_uav_state()[0][:2].copy()
        if before!=self.epoch:
            self.range=self.echo105.read(env,self.xy,h,self.epoch)
            self.z=h-self.range if self.range is not None else None

class Shift(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self,case,orders=2,known=False,camera=True,ridge=False,swap_seconds=60.,weight=.25,limit=250.,capture=False,home="A",first_wait=2.0):
        if home not in ("A","B") or not 0<=first_wait<=30:raise ValueError("home or first wait")
        self.near=home=="B";self.first_wait=first_wait
        self.case=case
        if not (case.startswith('R') and case[1:].isdigit() and (P/'plan'/(case+'.json')).is_file()):raise ValueError('case')
        self.orders=orders; self.known=known;self.camera=camera;self.ridge=ridge;self.capture=capture
        self.limit=limit;self.weight=weight;self.swap_seconds=swap_seconds
        if not (np.isfinite(limit) and limit>0 and np.isfinite(swap_seconds) and swap_seconds>=0):raise ValueError('timing')
        self.action_space=spaces.Discrete(len(ACTIONS))
        self.observation_space=spaces.Dict(dict(home=spaces.MultiBinary(2),instruments=space((20,)),route=space((2,9,3)),
            memory=space((4,)),candidate=space((2,9,3)),phase=spaces.Discrete(len(PHASES)+1),mask=spaces.MultiBinary(len(ACTIONS)),
            rgb=spaces.Box(0,255,(17,128,256,3),dtype=np.uint8),frame_mask=spaces.MultiBinary(17)))
        self._temp=None;self.e=None
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);self.close()
        self.seed0=42 if seed is None else int(seed)
        self.book=Account(self.orders,weight=self.weight)
        self.landings=[];self.points=[];self.records=[];self.receipts=[];self.radar=LocalHistory();self.steps=[];self.events=[];self.flown=0
        self._temp=tempfile.TemporaryDirectory(prefix='e65flight_')
        out=self.dir=Path(self._temp.name)
        scene=P/'static'/self.case
        for f in ['scene_meta.json','z_grid.npy','hfield.bin']:shutil.copyfile(scene/f,out/f)
        meta=json.loads((out/'scene_meta.json').read_text())

        p=self.plan79=json.loads((P/'plan'/(self.case+'.json')).read_text())
        from surface100 import apply
        apply(out,meta,self.case,p)
        self.world79={n:np.array(meta.pop('real_'+n),float) for n in 'AB'}
        self.d=p['d'];self.dh=p['dh'];self.start_soc=self.soc79
        assert not self.near and self.known and not self.ridge and self.orders==1
        self.home=dock.pad(out,meta,self.near,self.xy79)
        assert np.linalg.norm(self.home[:2]-self.world79['A'][:2])>8.
        self.za=self.home[2]+self.ground79
        meta.update(pad_A=[0.,0.,self.za],pad_B=[self.d,0.,self.za+self.dh],slope_deg_mean=float(np.rad2deg(np.arctan2(self.dh,self.d))))
        (out/'scene_meta.json').write_text(json.dumps(meta))
        half=(meta['nx']-1)/2
        (out/'terrain.xml').write_text(f'<mujoco model="yu"><asset><hfield name="terrain_hfield" file="{out}/hfield.bin" size="{half} 80 {meta["z_span"]} 10"/></asset><worldbody><geom name="terrain_geom" type="hfield" hfield="terrain_hfield" pos="{meta["x_min"]+half} 0 0" condim="3" friction="0.9 0.05 0.01"/></worldbody></mujoco>')
        self.last_peak=0.;self.saved=int(bool(self.known));self.finished=False;self.pending=False
        self.track=np.zeros((2,9,3));self.coarse=round(self.dh/10.)*10.
        # The task file is separate from the path archive. Never expose future item weights.
        job=json.loads((P/'scenario'/(self.case+'.json')).read_text())
        self._loads=self._planned_loads()
        if len(self._loads)!=self.orders or not all(5.<=k<=93.4 for k in self._loads):raise ValueError('no validated manifest')
        self.k=self._loads[0]
        self.params=job['params'];self.hold=job['hold'];self.caps=job['caps']
        self.track[0]=np.c_[p['light_y'],p['light_z'][1:-1],np.full(9,self.caps['light'])]
        self.track[1]=np.c_[p['heavy_y'],p['heavy_z'][1:-1],p['speed']]
        self.h0=self.za+np.array(p['light_z']);self.h1=self.za+np.array(p['heavy_z'])
        self._spawn()
        return self.observation(),{}
    def _spawn(self):
        if self.e is not None:self.e.close()
        self.frames=deque(maxlen=17)
        self.pending=False;self.landing=False;self.candidate=None
        self._frame_t=0.;self.sortie=0;self._newpoly=False;self._epoch=-1;self._open_leg()
        seed=self.seed0+self.book.swaps
        self.e=e=Plant(backend='mujoco',airframe='T100S',scene_dir=self.dir,max_laps=self.orders-self.book.delivered,
            start_soc_pct=self.start_soc if not self.book.swaps else 100.,wind_ms=0,wind_dir_deg=0,gust_amp_ms=0,
            payload_kg=self.k,anti_swing=True,canopy_aware_clearance=True,strict_canopy_collision=True,
            terminate_on_canopy_collision=False,include_radar_tension_obs=True,alt_limit_regime='t100s_120m_soft60',
            seed=seed,radar_surface_mode='empirical_3m',canopy_safety_mode='slope_aware')
        e._sense=SynchronizedReadings('e65',False,self.d);e._nominal_rise=self.coarse
        e._e64_vlight_mean=self.params['light']['vmean'];e._extra_hold=self.hold
        e._edit=np.zeros(3);e._fade=0.;e._defer_lap_decision=True
        e.near=self.near;e.prior_origin=self.plan79['origin'];e.shifts=[];e.initial_curve=np.array(self.plan79['first'])
        e.reset(seed=seed)
        e.heading73=[];e.light_clear={};e.contact70={};e.heavy70={}
        e.sling_ids={e._model.geom('sling_seg_geom_'+str(i)).id for i in range(8)}|{e._model.geom('sling_hook_geom').id}
        e.mass_log=[];e.return_mass=0.;e.mass_change=rig.change;e.hook_landed=rig.landed;e.return_clr=1e3
        e.original_inertia=e._model.body_inertia[e._hook_body_id].copy()
        assert abs(e._config.sling_length_m-((8. if e.near else 16.3) if ADAPT else 12.))<1.e-6
        assert e._dt==.002 and e._n_substeps==25 and e.asymmetric_climb_cap_m is None
        z100=np.load(self.dir/'z_grid.npy')
        m100=e._model
        v100=m100.hfield_data.reshape(z100.shape)*m100.hfield_size[0,2]
        assert np.max(abs(z100-v100))<.0001,(self.case,z100.min(),z100.max(),np.max(abs(z100-v100)))
        dock.start(e,self.near,engine,self.first_wait,self.home)
        from echo105 import Echo
        e._sense.echo105=Echo(self.case,self.home,seed,self.world79["B"][:2].copy())
        e.approaches=[];e.peaks={};e.support=0.;e.first_trim=None;e.max_share=0.
        self.optic=e.obs79=optics79.Optics(e,self.world79,self.arm79,engine)
        e.audit81=observe81.Meter(e,self.profile81)
        self._route();self._picture()
        self.records.append((self.book.seconds,'launch',self.book.swaps,e._lap_idx,e._soc_pct,*e._get_uav_state()[0],self.book.wh))
    def _route(self):
        e=self.e
        e._profile_x=np.linspace(0.,self.d,11);e._profile_h=self.h0.copy()
        e._loaded_s=e._profile_x.copy();e._loaded_z=self.h1.copy()
        self.light=list(zip(GRID*self.d,self.track[0,:,0]))
        self.heavy=list(zip((1-GRID)*self.d,self.track[1,:,0]))
    def _open_leg(self):
        self.samples=[[],[]];self.pings=[];self.last_phase=None;self.manual=False;self.lap_time=0.
    def _picture(self):
        if self.camera:
            pair=self.e.render_dual_fpv(128,128)
            if self.frames and abs(self.e._t_s-self._frame_t-.25)>.025:self.frames.clear()
            self._frame_t=self.e._t_s
            self.frames.append(np.concatenate([pair['forward_fpv'],pair['nadir_belly']],axis=1))
    def _key(self):
        return {'CRUISE_TO_B':0,'CLIMB_CRUISE_TO_A':1}.get(self.e._phase,-1)
    def mask(self):
        ok=np.zeros(len(ACTIONS),np.int8)
        if self.finished:return ok
        if self.pending:
            if self.book.delivered==self.orders:ok[12]=1
            else:
                ok[[8,10]]=1
                if self.candidate is not None:ok[[9,11]]=1
        else:
            ok[0]=1
            if self._key()>=0:
                ok[1:6]=1;ok[6]=int(self.e._edit[2]>0);ok[7]=int(self.manual)
        return ok
    def observation(self):
        e=self.e;pos,_,vel,_=e._get_uav_state()
        rgb=np.zeros((17,128,256,3),np.uint8);fm=np.zeros(17,np.int8)
        if self.frames:rgb[-len(self.frames):]=np.array(self.frames);fm[-len(self.frames):]=1
        read=e._sense.range
        ins=[pos[0],pos[1],pos[2]-self.za,*vel,e._soc_pct,self.k if e._is_loaded else 0.,int(e._is_loaded),
             float(read or 0.),int(read is not None),self.d,self.coarse,self.orders-self.book.delivered,
             self.saved,self.flown,*e._edit,float(self.manual)]
        m=np.zeros(4,np.float32)
        if self.radar.past:
            pred,n,spread,stable=self.radar.read(self.book.seconds+1e-6,np.array([pos[:2]]),np.array([pos[2]-self.za]))
            if n[0]:m[:]=[pred[0],n[0],spread[0],stable[0]]
        phase=len(PHASES) if self.pending else PHASES.index(e._phase) if e._phase in PHASES else 0
        return dict(home=np.array([self.near,e.returning],np.int8),instruments=np.array(ins,np.float32),phase=phase,route=self.track.astype(np.float32),memory=m,candidate=(self.candidate.copy() if self.pending and self.candidate is not None else np.zeros_like(self.track)).astype(np.float32),
                    mask=self.mask(),rgb=rgb,frame_mask=fm)
    def _learnable(self):
        profile=np.zeros_like(self.track)
        for i,part in enumerate(self.samples):
            if len(part)<2:return None
            d=np.array(part);keep=np.r_[True,d[1:,0]>np.maximum.accumulate(d[:-1,0])]
            d=d[keep]
            if d[0,0]>.1 or d[-1,0]<(.8 if self.near and i==0 else .9):return None
            # Keep the old reference at unvisited grid points near B.
            covered=(GRID>=d[0,0])&(GRID<=d[-1,0])
            profile[i]=self.track[i].copy()
            for j in range(3):profile[i,covered,j]=np.interp(GRID[covered],d[:,0],d[:,j+1])
        return profile
    def _decision(self,action):
        e=self.e
        self.pending=False
        if action in (9,11):
            self.track=self.candidate.copy();self.saved+=1
            self.h0[1:-1]=self.za+self.track[0,:,1];self.h1[1:-1]=self.za+self.track[1,:,1]
            self._route()
        self.events.append((self.book.seconds,ACTIONS[action],self.saved,self.book.delivered))
        self.landing=action in (10,11,12)
        if self.book.delivered<self.orders:self.k=self._loads[self.book.delivered]
        if self.near:topology.near_decision(e,self.landing,self.k,self.heavy)
        else:e._apply_lap_plan(dict(payload_kg=self.k,action='swap_battery' if self.landing else 'continue'))
        self._open_leg()
        e._edit[:]=0.
    def _commands(self):
        e=self.e
        if self.sortie==1 or (e._lap_idx>1 or self.near) and e._phase=='RECLIMB_A' and self._newpoly:
            e._poly_to_B=engine._PolylineTracker(self.light,e.home[:2] if self.sortie==1 and not e.near else e._pad_A_pos[:2],e._pad_B_pos[:2])
            e._custom_waypoints_xyz=list(reversed(self.heavy));self._newpoly=False
        tag='loaded' if e._is_loaded else 'light'
        leg=self._key()
        if self.last_phase!=e._phase:
            e._edit[:]=0.;self.manual=False;self.last_phase=e._phase
        if leg>=0:
            pos,_,vel,_=e._get_uav_state()
            p=pos[0]/self.d if not leg else 1-pos[0]/self.d
            self.samples[leg].append((p,pos[1],pos[2]-self.za,np.linalg.norm(vel[:2])))
            e._fade=float(np.clip(min(p,1.-p)*8.,0,1))
        if self.sortie!=1 and self.sortie%2:return
        v=self.caps[tag] if tag=='light' else self.params[tag]['vmean']
        if leg>=0:
            lead=p+(0.55*np.linalg.norm(vel[:2])/self.d if leg else 0.)
            v=np.clip(np.interp(lead,GRID,self.track[leg,:,2])+e._edit[0],4.,self.caps[tag])
        e.set_live_params(v_cruise_ms=float(v))
        e._h_out_active=self.params['light']['h_target'];e._h_in_active=self.params['loaded']['h_target']
        e._v_up_active=self.params[tag]['up'];e._v_dn_active=self.params[tag]['down']
    def step(self,action):
        if self.finished:raise RuntimeError('episode ended')
        if not self.action_space.contains(action) or not self.mask()[action]:raise ValueError('masked action')
        old=self.book.cost();e=self.e
        if self.pending:
            self._decision(action)
            self._newpoly=True
        elif action:
            if action==7:e._edit[:]=0.;self.manual=False
            else:
                if not self.manual:self.book.interventions+=1
                self.manual=True
                j=(action-1)//2
                e._edit[j]=np.clip(e._edit[j]+[-.5,.5,.75,-.75,1.,-1.][action-1],[-2.,-4.,0.][j],[2.,4.,6.][j])
        t0=e._t_s;w0=e._propulsion.energy_Wh;term=trunc=False
        arrived=False
        for i in range(5):
            old_load=e._is_loaded
            _,_,term,trunc,info=e.step(np.zeros(4,np.float32))
            if old_load!=e._is_loaded:
                if e._is_loaded:
                    assert abs(e._model.body_mass[e._bundle_body_id]-self.k)<1.e-5
                    assert abs(e._m_payload_kg-self.k)<1.e-5
                self.records.append((self.book.seconds+e._t_s-t0,'hook' if e._is_loaded else 'release',self.book.swaps,e._lap_idx,e._soc_pct,*e._get_uav_state()[0],self.book.wh+e._propulsion.energy_Wh-w0))
            if e.returning and not self.landing and e._phase=='CRUISE_TO_B' and np.linalg.norm(e._get_uav_state()[0][:2]-e.home[:2])<=15.:
                arrived=True
            self.last_peak=max(self.last_peak,e._last_tension_N)
            self.sortie+=1
            self._commands()
            if self.capture and (self.sortie==1 or self.sortie%2==0 or term or trunc or arrived or e._pending_lap_decision):
                x,_,v,_=e._get_uav_state()
                self.steps.append([e._t_s,*x,*v,e._soc_pct,e._propulsion.energy_Wh,e._last_tension_N,e._phase,self.book.swaps])
            if e._sense.epoch!=getattr(self,'_epoch',-1):
                self._epoch=e._sense.epoch
                if e._sense.z is not None and self._key()>=0:
                    x=e._sense.xy
                    self.pings.append([x[0],x[1],e._sense.z-self.za,e._sense.range])
            if arrived or term or trunc or e._n_violations or e._failure_reason or e._pending_lap_decision or e._t_s>=self.limit*max(1,e._lap_idx):break
        self.book.use(e._t_s-t0,max(0.,e._propulsion.energy_Wh-w0))
        self._picture()
        if e._n_violations or e._failure_reason or trunc or (term and not e._success):
            self.book.failure=e._failure_reason or 'engine_failure'
        elif e._t_s>=self.limit*max(1,e._lap_idx):
            self.book.failure='timeout';trunc=True
        elif e._pending_lap_decision:
            assert e._stable_ticks>=100 and abs(e._last_lap_stats['payload_kg']-self.k)<1e-5
            self.receipts.append(e._drop_evidence)
            self.book.drop(float(e._last_lap_stats['payload_kg']))
            self.flown+=1
            self.events.append((self.book.seconds,'delivered',self.saved,self.book.delivered))
            self.records.append((self.book.seconds,'receipt',self.book.swaps,e._lap_idx,e._soc_pct,*e._get_uav_state()[0],self.book.wh))
            if self.near:
                if CARRY:rig.change(e,True,"return",engine.mujoco)
                topology.go_home(e)
                self._newpoly=True
            else:self.pending=True
        elif arrived:
            assert self.near and e.returning and self.flown==self.book.delivered
            self.pending=True
        elif term:
            if not self.landing:raise RuntimeError('unexpected landing')
            assert e._ground_ticks>=100
            self.landings.append(e._dock_log)
            self.records.append((self.book.seconds,'land',self.book.swaps,e._lap_idx,e._soc_pct,*e._get_uav_state()[0],self.book.wh))
            if e._soc_pct<20:self.book.low+=1
            if self.book.delivered<self.orders:
                self.book.use(self.swap_seconds,0.);self.book.swaps+=1;self._spawn()
                term=False
        if self.pending:
            self.points.append((self.book.seconds,e._soc_pct,self.book.wh,self.book.delivered,self.book.swaps,float(np.linalg.norm(e._get_uav_state()[0][:2]-e.home[:2]))))
            self.candidate=self._learnable()
            if self.pings:
                ping=np.array(self.pings)
                self.radar.finish(self.book.seconds,ping[:,:2],ping[:,2]+ping[:,3],ping[:,3])
        self.finished=bool(self.book.failure or term or trunc)
        truncated=False  # The internal mission deadline is a terminal failure; never bootstrap it.
        if self.finished and e._soc_pct<20 and self.book.failure:self.book.low+=1
        return self.observation(),old-self.book.cost(),self.finished and not truncated,truncated,(self.book.metrics() if self.finished else {})
    def close(self):
        if self.e is not None:self.e.close();self.e=None
        if self._temp is not None:self._temp.cleanup();self._temp=None

