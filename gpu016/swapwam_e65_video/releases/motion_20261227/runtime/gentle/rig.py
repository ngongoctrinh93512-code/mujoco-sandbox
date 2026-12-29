"""Controlled gear changes for retrospective replays only."""
import numpy as np,inspect,textwrap
DELTA=13.42
def builder(engine,adapt):
    f=engine.ZhushanSlingEnv._ensure_mujoco_model
    src=textwrap.dedent(inspect.getsource(f))
    key='self._config = SimConfig('
    assert src.count(key)==1
    if adapt:src=src.replace(key,key+'\n        sling_length_m=(8. if self.near else 16.3),')
    scope={}
    exec(compile(src,'e69_builder','exec'),vars(engine),scope)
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
        put('                if self._hook_dwell_timer >= dwell_req and tip_horiz<.30 and tip_dz<.50 and np.linalg.norm(hook_tip_vel)<.80:', '''                if self._hook_dwell_timer >= dwell_req and tip_horiz<.30 and tip_dz<.50 and np.linalg.norm(hook_tip_vel)<.80:
                    if self.return_mass:
                        self.mass_change(self,False,"exchange",mujoco)''')
        put('            if self._land_substage=="CLEAR_HOOK":','''            if self.return_mass and self.hook_landed(self) and np.linalg.norm(hook_tip_pos[:2]-self._pad_B_pos[:2])<6.:
                self.mass_change(self,False,"land",mujoco)
            if self._land_substage=="CLEAR_HOOK":''')
        put('m_eff_kg=self._m_eff,','m_eff_kg=self._m_eff+self.return_mass,')
        put('        R_uav = quat_wxyz_to_rotmat(uav_quat)','''        if self.return_mass and active_phase=="CRUISE_TO_B":
            self.return_clr=min(self.return_clr,hook_agl)
            if hook_agl<COLLISION_CLEARANCE_M:
                self._failure_reason="return_ground"
                terminated=True
                break
        R_uav = quat_wxyz_to_rotmat(uav_quat)''')
    return s
