import numpy as np,struct
from pathlib import Path

class Readings:
    def __init__(self,mode,trace,dist):
        self.mode=mode
        self.trace=trace
        self.dist=dist
        self.epoch=-1
        self.z=None
        self.range=None
        self.rows=[]
        self.ok=0
        self.missing=0
    def read(self,env,t,h):
        epoch=int((t+1e-8)*5)
        if epoch==self.epoch:return
        self.epoch=epoch
        # The last completed sensor update precedes this substep.
        self.z=self.range=None
        if env._last_radar_locked and env._last_radar_source_mode=='mmwave_f14_6' and 0.1<=env._last_radar_obs_m<=59.3:
            self.range=float(env._last_radar_obs_m)
            self.z=float(h)-self.range
            self.ok+=1
        else:
            self.missing+=1
    def record(self,t,uav,vel,target,ref,cmd,v,a,thrust,torque):
        if self.trace and uav[0]<self.dist*.63:
            self.rows.append((t,*uav,*vel,self.range if self.range is not None else -1.,*target,*ref,*cmd,*v,*a,thrust,*torque))
    def dump(self,path):
        if self.trace:np.savez_compressed(path/'control.npz',x=np.array(self.rows))
def change_world(path,geo,d):
    x=geo['x_min']+np.arange(geo['nx'])
    z=np.load(path/'z_grid.npy')
    mask=np.maximum(0.,1.-np.abs(x-.63*d)/9.)**2
    margin=(geo['z_span']-z.max(0))
    delta=np.minimum(21.*mask,np.maximum(0.,margin-.1))
    assert delta.max()>8.
    z=(z+delta).astype('<f4')
    np.save(path/'z_grid.npy',z)
    (path/'hfield.bin').write_bytes(struct.pack('<ii',*z.shape)+(z/geo['z_span']).astype('<f4').tobytes())
    return float(x[delta>0][0]-1),float(delta.max())
def revise(fn,local):
    def patch(a,b):
        nonlocal fn
        assert fn.count(a)==1,a
        indent=fn[:fn.index(a)].split('\n')[-1]
        fn=fn.replace(a,b.replace('\n','\n'+indent))
    def span(a,b,rep):
        nonlocal fn
        at=fn.index(a);end=fn.index(b,at)
        indent=fn[:at].split('\n')[-1]
        fn=fn[:at]+rep.replace('\n','\n'+indent)+fn[end:]
    key='damping_weight = 1.0'
    patch(key,'self._sense.read(self, self._t_s, float(uav_pos[2]))\n'+key)
    key='prop_res = self._propulsion.step_actuators_and_power('
    patch(key,'if not is_arming_step and self._sense.trace:\n    self._sense.record(self._t_s,uav_pos,uav_vel,self._cur_target_pos,self._ref_pos,p_cmd,v_cmd,a_cmd_total,thrust_N,torque_Nm)\n'+key)
    if not local:return fn
    # Preserve physical checks and end-of-step measurements. Restrict only commands.
    a=fn.index('damping_weight = 1.0')
    b=fn.index('if is_arming_step:\n',fn.index('self._se3.compute_control('))
    header=fn[:a];footer=fn[b:];fn=fn[a:b]
    span('target_z = max(float(self._pad_A_pos','target_pos = np.array([self._pad_A_pos','target_z = float(self._pad_A_pos[2]) + h_out\n')
    span('wp_z_floor = self._extract_waypoint_z_floor','blend_r = 14.0',"""z_corr = local_z + h_out if known else -np.inf
z_hover_B = float(self._pad_B_pos[2]) + float(self._config.sling_length_m) + 3.0
""")
    span('z_lift = max(', 'vz_cap = min(v_up',"""z_lift = float(self._pad_B_pos[2]) + max(float(self._config.sling_length_m) + 6.5, h_in + 1.5)
""")
    span('chm_u = self._effective_canopy_h','descent_s = self.d_m',"""z_target = local_z + max(h_in, float(self._config.sling_length_m)+6.5) if known else -np.inf
""")
    fn=fn.replace('max(float(self._pad_A_pos[2]), self._ground_z(self._pad_A_pos[0], self._pad_A_pos[1]))','float(self._pad_A_pos[2])')
    fn=fn.replace('uav_ground_z + float(self._config.sling_length_m) + 1.5','float(self._pad_B_pos[2]) + float(self._config.sling_length_m) + 1.5')
    fn=fn.replace('bundle_agl','pad_bundle_agl').replace('uav_agl','observed_range')
    assert all(k not in fn for k in ['_ground_z','_corridor_altitude','_effective_canopy_h','_terrain_query','compute_safe_altitude','_extract_waypoint_z_floor','_last_uav_agl','_last_radar_obs_m'])
    # Unknown is a sentinel for scheduling, never submitted as a valid measurement.
    prep=['local_z = self._sense.z','known = local_z is not None',
          'pad_h = self._pad_B_pos[2] if active_phase in ("LIFT_OFF_B","DESCEND_HOOK_B") else self._pad_A_pos[2]',
          'pad_bundle_agl = float(bundle_pos[2]-pad_h)',
          'observed_range = self._sense.range if known else (float(uav_pos[2]-pad_h) if active_phase not in ("CLIMB_CRUISE_TO_A","CRUISE_TO_B") else 0.)']
    indent=header.split('\n')[-1]
    return header+('\n'+indent).join(prep)+'\n'+indent+fn+footer
