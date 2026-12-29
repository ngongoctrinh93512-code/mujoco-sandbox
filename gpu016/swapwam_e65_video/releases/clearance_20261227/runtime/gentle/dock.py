"""Independent work, pickup and release positions with a physical landing test."""
import numpy as np,struct
from pathlib import Path
from scipy.ndimage import map_coordinates
import topology
def pad(path,meta,near):
    # Coordinates in the A->B frame. Componentwise medians of launch - working pad, Dec 7 and 22.
    b=np.array(meta['pad_B'] if near else meta['pad_A'])
    x,y=b[:2]+([-1.4,2.62] if near else [13.91,-4.90])
    z=np.load(path/'z_grid.npy')
    u=x-meta['x_min'];v=y-meta['y_min']
    h=b[2] if near else float(map_coordinates(z,[[v],[u]],order=1)[0])
    Y,X=np.indices(z.shape)
    w=np.clip((5.-np.hypot(X-u,Y-v))/2.,0.,1.)
    z=((1.-w)*z+w*h).astype('<f4')
    assert 0<=z.min() and z.max()<=meta['z_span']+.001
    np.save(path/'z_grid.npy',z)
    (path/'hfield.bin').write_bytes(struct.pack('<ii',*z.shape)+(z/meta['z_span']).astype('<f4').tobytes())
    return np.array([x,y,h])
def start(e,near,engine,first_wait,home):
    m=e._model
    ids=np.array([m.geom('sling_seg_geom_'+str(i)).id for i in range(8)])
    floor=m.geom('terrain_geom').id
    assert len(set(ids))==8 and m.geom_priority[floor]==0 and np.all(m.geom_priority[ids]==0)
    assert np.all(m.geom_friction[ids,0]==1.) and m.geom_friction[floor,0]==.9
    assert np.all(m.geom_condim[ids]==m.geom_condim[floor])
    assert np.all(m.geom_solref[ids]==m.geom_solref[floor]) and np.all(m.geom_solimp[ids]==m.geom_solimp[floor])
    m.geom_friction[ids,0]=.6
    m.geom_priority[ids]=1
    e.near=near;e.returning=False;e.finish_return=False
    e.home=home.copy();e.first_wait=float(first_wait)
    assert not e.include_arming and e._phase=='TAKEOFF_A'
    alt=e._uav_spawn_qpos[2]-e._pad_A_pos[2]
    e._uav_spawn_qpos[:3]=e.home+[0.,0.,alt]
    e._data.qpos[e._uav_qpos_adr:e._uav_qpos_adr+7]=e._uav_spawn_qpos
    engine.mujoco.mj_forward(e._model,e._data)
    e._ref_pos=e._get_uav_state()[0].copy()
    e._cur_target_pos=e.home.copy()
    e._rc_pos_xyz=e.home+[0.,0.,1.6]
    e._last_radar_locked=False
    e._skids=[e._model.geom(n).id for n in ('skid_left','skid_right')]
    e._floor=e._model.geom('terrain_geom').id
    e._ground_ticks=0;e._dock_log=None;e._land_started=None
    e._touch=touch
def touch(e,uav,vel):
    if e._land_started is None:e._land_started=e._t_s
    active=set()
    for c in e._data.contact:
        i,j=c.geom
        if i==e._floor:i,j=j,i
        if j==e._floor and i in e._skids and c.efc_address>=0 and c.dist<=.001:active.add(int(i))
    dist=float(np.linalg.norm(uav[:2]-e.home[:2]));speed=float(np.linalg.norm(vel))
    good=len(active)==2 and dist<=1.5 and speed<=.25 and not e._is_loaded
    e._ground_ticks=(e._ground_ticks+1) if good else 0
    e._dock_log=(e._t_s,dist,speed,len(active),e._ground_ticks,float(uav[2]-e.home[2]))
    return e._ground_ticks>=100
def patch(s):
    s=topology.patch(s)
    def put(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    put('        pad_bundle_agl =', '''        if active_phase in ("LAND_A","TAKEOFF_A"):pad_h=self.home[2]
        pad_bundle_agl =''')
    put('            target_z = float(self._pad_A_pos[2]) + h_out\n            target_pos = np.array([self._pad_A_pos[0], self._pad_A_pos[1], target_z], dtype=np.float64)', '''            origin=self.home if active_phase=="TAKEOFF_A" else self._pad_A_pos
            target_z = max(float(self._pad_A_pos[2]),float(origin[2])) + h_out
            target_pos = np.array([origin[0], origin[1], target_z], dtype=np.float64)''')
    a=s.index('            uav_err_xy = self.home[:2] - uav_pos[:2]')
    b=s.index('                    self._success = True',a)
    s=s[:a]+'''            if self._land_substage=="CLEAR_HOOK":
                self._dock_origin=uav_pos.copy()
                self._dock_z=max(self.home[2],self._dock_origin[2]-float(self._config.sling_length_m))+float(self._config.sling_length_m)+2.
                self._land_substage="LIFT_CLEAR"
                self._hover_trim_xy[:]=0.
            if self._land_substage in ("LIFT_CLEAR","TO_HOME"):
                at_start=self._land_substage=="LIFT_CLEAR"
                dest=self._dock_origin if at_start else self.home
                target_pos=np.array([*dest[:2],self._dock_z])
                self._cur_target_pos=target_pos
                self._ref_pos,self._ref_vel,self._ref_acc=_advance_pos_vel(
                    self._ref_pos,self._ref_vel,target_pos,2.,1.25,1.5,-1.5,1.5,2.4,dt)
                if (np.linalg.norm(uav_pos-target_pos)<.8 and np.linalg.norm(uav_vel)<.7):
                    self._land_substage="TO_HOME" if at_start else "DESCEND_LAND"
                    self._phase_t=0.
                    self._hover_trim_xy[:]=0.
            else:
                uav_err_xy=self.home[:2]-uav_pos[:2]
                self._hover_trim_xy=np.clip(self._hover_trim_xy+.15*uav_err_xy*dt,-.6,.6)
                extra_acc_trim=self._hover_trim_xy.copy()
                target_pos=self.home+[0.,0.,.34]
                self._cur_target_pos=target_pos
                vz_down=-.65 if observed_range<2. else -min(v_dn,2.2)
                self._ref_pos,self._ref_vel,self._ref_acc=_advance_pos_vel(
                    self._ref_pos,self._ref_vel,target_pos,1.5,1.,1.,vz_down,1.,2.8,dt)
                if self._phase_t>32.:
                    self._failure_reason="touchdown_timeout"
                    truncated=True
                    break
                if self._touch(self,uav_pos,uav_vel):
'''+s[b:]
    return s

