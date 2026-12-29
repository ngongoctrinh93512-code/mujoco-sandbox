"""Controlled gear changes for retrospective replays only."""
import numpy as np,inspect,textwrap
DELTA=13.42
def builder(engine,adapt):
    f=engine.ZhushanSlingEnv._ensure_mujoco_model
    src=textwrap.dedent(inspect.getsource(f))
    key='self._config = SimConfig('
    assert src.count(key)==1
    if adapt:src=src.replace(key,key+'\n        sling_length_m=(8. if self.near else 16.3),')
    needle='self._model = mujoco.MjModel.from_xml_path(tmp_xml)'
    assert src.count(needle)==1
    src=src.replace(needle,'_add(tmp_xml,self.scene_meta)\n        '+needle)
    scope={}
    exec(compile(src,'e70_builder','exec'),dict(vars(engine),_add=add),scope)
    return scope['_ensure_mujoco_model']
def change(e,on,reason,mj):
    assert e.near and not e._is_loaded and not e._data.eq_active[e._hook_weld_id]
    assert (e.return_mass==0.)==on
    site,v=e._get_site_pos_vel(e._hook_tip_id,e._hook_body_id)
    origin=e._pad_A_pos if on else e._pad_B_pos
    xy=np.linalg.norm(site[:2]-origin[:2])
    b=e._hook_body_id;m=e._model
    assert abs(m.body_mass[b]-(1.2+e.return_mass))<1e-7
    x=e._data.qpos.copy();u=e._data.qvel.copy()
    before=e._propulsion.energy_Wh
    mass=DELTA if on else 0.
    m.body_mass[b]=1.2+mass
    m.body_inertia[b]=e.original_inertia*((1.2+mass)/1.2)
    if e._scratch_data is None:e._scratch_data=mj.MjData(m)
    mj.mj_setConst(m,e._scratch_data)
    mj.mj_forward(m,e._data)
    assert np.array_equal(e._data.qpos,x) and np.array_equal(e._data.qvel,u)
    assert e._propulsion.energy_Wh==before
    assert abs(m.body_subtreemass[e._uav_body_id]-e._m_unloaded_kg-mass)<1.e-6
    e.return_mass=mass
    e.mass_log.append(dict(t=e._t_s,wh=before,soc=e._soc_pct,lap=e._lap_idx,phase=e._phase,action=reason,mass=mass,
                        offset=xy,z=site[2]-origin[2],speed=np.linalg.norm(v),kg=m.body_mass[b]))
def landed(e):
    g=e._model.geom('sling_hook_geom').id
    return any(c.efc_address>=0 and c.dist<=.001 and g in c.geom and e._floor in c.geom for c in e._data.contact)
def patch(s,adapt,carry):
    def put(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    if adapt:put('z_hold = pad_A_gz + h_in','z_hold = pad_A_gz + (h_in if self.near else max(h_in,self._config.sling_length_m+2.5))')
    if carry:
        anchor='        elif active_phase == "DESCEND_HOOK_B":'
        put(anchor, SUPPORT+anchor)
        put('                if self._hook_dwell_timer >= dwell_req and tip_horiz<.30 and tip_dz<.50 and np.linalg.norm(hook_tip_vel)<.80:', '''                valid=tip_horiz<.30 and tip_dz<.50 and np.linalg.norm(hook_tip_vel)<.80
                if self._lap_idx>1:
                    assert self.support_clock is not None and self.return_mass==0.
                    self.firm=self.firm+1 if valid else 0
                    ready=self._t_s-self.support_clock>=16.9 and self.firm>=100
                else:ready=self._hook_dwell_timer>=dwell_req
                if ready and valid:''')
        put('m_eff_kg=self._m_eff,','m_eff_kg=self._m_eff+self.return_mass,')
        put('        R_uav = quat_wxyz_to_rotmat(uav_quat)','''        if self.rack_z and self._data.ncon:
            for ct in self._data.contact:
                if ct.efc_address>=0 and ct.dist<=.001 and self.receiver in ct.geom:
                    other=ct.geom[0] if ct.geom[1]==self.receiver else ct.geom[1]
                    if other!=self._model.geom("sling_hook_geom").id:
                        self._failure_reason="receiver_collision"
                        terminated=True
                        break
                    if not self.return_mass:self.empty_contact+=dt
            if terminated:break
        if self.return_mass and active_phase=="CRUISE_TO_B":
            self.return_clr=min(self.return_clr,hook_agl)
            if hook_agl<COLLISION_CLEARANCE_M:
                self._failure_reason="return_ground"
                terminated=True
                break
        R_uav = quat_wxyz_to_rotmat(uav_quat)''')
    return s

import os,xml.etree.ElementTree as ET
HEIGHT=float(os.environ['STAND'])
assert HEIGHT in (0.,1.9)
def add(path,meta):
    if not HEIGHT:return
    tree=ET.parse(path);world=tree.getroot().find('worldbody')
    x,y,z=meta['pad_B']
    ET.SubElement(world,'geom',name='receiver',type='box',contype='1',conaffinity='4',pos=f'{x} {y-1.6} {z+HEIGHT-.10}',size='1.2 .92 .1',friction='0.7 .02 .01')
    tree.write(path)
SUPPORT='''        elif active_phase in ("DESCEND_HOOK_B","LAND_A") and self.return_mass:
            assert self.near and not self._is_loaded
            if self.transfer is None:
                self.transfer={"start":self._t_s,"first":None,"stable":0,"lower":False,"phase":active_phase}
            tr=self.transfer
            if tr["first"] is None:
                hook_sw = self._antiswing.compute_swing_state(hook_top_pos, hook_top_vel, hook_tip_pos, hook_tip_vel, dt)
                hook_damp_xy = np.clip(
                    np.array([10.0 * hook_sw.theta_x - 1.8 * hook_sw.dtheta_x, 10.0 * hook_sw.theta_y - 1.8 * hook_sw.dtheta_y]),
                    -2.5,
                    2.5,
                )
                extra_acc_trim=hook_damp_xy
            target_pos=self._pad_B_pos.copy()+np.array([0.,-1.6,self.rack_z])
            err=float(np.linalg.norm(hook_tip_pos[:2]-target_pos[:2]))
            rate=float(np.linalg.norm(hook_tip_vel))
            if err<.8 and rate<.9 and np.linalg.norm(uav_vel)<.55:
                tr["lower"]=True
            target_pos[2]+=float(self._config.sling_length_m)+(.12 if tr["lower"] else 1.65)
            self._cur_target_pos=target_pos
            self._ref_pos,self._ref_vel,self._ref_acc=_advance_pos_vel(
                self._ref_pos,self._ref_vel,target_pos,2.,1.25,1.5,(-.28 if hook_tip_pos[2]-self._pad_B_pos[2]-self.rack_z<.7 else -.8) if tr["lower"] else -1.7,1.5,2.4,dt)
            gid=self._model.geom("sling_hook_geom").id
            touched=any(c.efc_address>=0 and c.dist<=.001 and gid in c.geom and self.receiver in c.geom for c in self._data.contact)
            if touched and tr["first"] is None:tr["first"]=[self._t_s,err,rate,*uav_vel,float(uav_pos[2]-self._pad_B_pos[2])]
            tr["stable"]=tr["stable"]+1 if touched and err<1. and rate<=.5 and tr["lower"] else 0
            if tr["stable"]>=100:
                self.mass_change(self,False,"support",mujoco)
                self.mass_log[-1].update(tr)
                self.support_clock=tr["first"][0]
                self.firm=0
                self.transfer=None
                self._phase_t=0.;self._hover_trim_xy[:]=0.
                self._antiswing.reset()
            elif self._t_s-tr["start"]>32.:
                self._failure_reason="receiver_timeout"
                truncated=True
                break
'''
