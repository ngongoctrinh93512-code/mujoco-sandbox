"""Read the solver result at the top of each 2 ms substep, before new commands."""
import numpy as np
import mujoco as mj
def patch(s):
    a='        damping_weight = 1.0'
    assert s.count(a)==1
    return s.replace(a,'''        self.audit81.read(self,active_phase,uav_pos,uav_vel,bundle_pos,bundle_vel,bundle_agl,pad_bundle_agl)
'''+a)
cols='t phase u v h vx vy vz bx by bz bvx bvy bvz agl pad ag_ref rf_vz soc wh contact support tension twist linked loaded timer calm dwell weight'
stage={'LIFT_OFF_B':1,'CLIMB_CRUISE_TO_A':2,'WAIT_SETTLE':3,'DESCEND_RELEASE':4,'DWELL_RELEASE':5}
class Meter:
    def __init__(self,e,profile):
        self.profile=profile
        self.rows=[];self.prev=None;self.counter=0;self.trace=[];self.buf=np.zeros(6)
        self.kg=float(e._m_payload_kg)
        self.origin=e._pad_A_pos.copy()
        self.legacy=float(e._ap_base['release_s'])
        assert self.legacy==8.8
    def read(self,e,phase,pos,vel,bp,bv,agl,above):
        key=e._settle_substage if phase=='SETTLE_RELEASE_A' else phase
        k=stage.get(key,0)
        if not k:return
        self.counter+=1
        link=int(e._data.eq_active[e._hook_weld_id])
        new=(k,link,int(e._is_loaded))
        if self.prev!=new:self.trace.append([e._t_s,*new,e._soc_pct,e._total_energy_wh,e._phase_t,e._release_dwell_timer])
        # 500Hz near unloading, 50Hz on the other stages. Do not infer contact from render height.
        if k<3 and self.prev==new and self.counter%10:return
        self.prev=new
        f=0.;n=0
        for idx,c in enumerate(e._data.contact):
            if c.efc_address<0 or c.dist>.001:continue
            i,j=c.geom
            if e._floor not in (i,j):continue
            if e._model.geom_bodyid[j if i==e._floor else i]!=e._bundle_body_id:continue
            n+=1
            mj.mj_contactForce(e._model,e._data,idx,self.buf)
            f+=float(self.buf[:3]@c.frame.reshape(3,3)[:,2])*(1. if i==e._floor else -1.)
        # Read previous solved reaction. RNE post-constraint is used by the base engine too.
        tension=e._compute_tension_N()
        self.rows.append((e._t_s,k,*pos,*vel,*bp,*bv,agl,above,e._ref_pos[2],e._ref_vel[2],e._soc_pct,e._total_energy_wh,n,f,tension,e._last_swing_deg,link,int(e._is_loaded),e._phase_t,e._settle_calm_timer,e._release_dwell_timer,e._m_eff))
