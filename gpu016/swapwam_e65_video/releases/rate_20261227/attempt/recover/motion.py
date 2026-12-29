"""Offline hypothesis only. A loaded lift followed by set-down at the pickup, without any delivery."""
import numpy as np
def patch(s):
    anchor='        elif active_phase == "LIFT_OFF_B":'
    assert s.count(anchor)==1
    s=s.replace(anchor,'''        elif active_phase=="LIFT_OFF_B" and self.local.pending(self):
            retry=self.local
            target_pos,vz_down,vz_up=retry.update(self,uav_pos,uav_vel,bundle_pos,bundle_vel,bundle_agl,dt,mujoco)
            self._cur_target_pos=target_pos
            self._ref_pos,self._ref_vel,self._ref_acc=_advance_pos_vel(
                self._ref_pos,self._ref_vel,target_pos,1.,1.,1.,vz_down,vz_up,2.5,dt)
            if retry.fail:
                self._failure_reason=retry.fail
                terminated=True
                break
'''+anchor)
    key='if active_phase == "SETTLE_RELEASE_A":\n                last_int'
    assert s.count(key)==1
    i=s.index('        elif active_phase == "LIFT_OFF_B":')
    s=s[:i]+EMPTY+s[i:]
    return s.replace(key,'if active_phase=="SETTLE_RELEASE_A" or (active_phase=="LIFT_OFF_B" and self.local.contact_mode):\n                last_int')
class Motion:
    def __init__(self,lap=0,rise=5.):
        if not isinstance(lap,int) or lap<0 or not 3<=rise<=26:raise ValueError('invalid event')
        self.lap=lap;self.rise=rise
        self.mode='start';self.contact_mode=False;self.stable=0;self.fail=''
        self.log=[];self.high=0.;self.offset=0.;self.peak=0.;self.air=0.
    def pending(self,e):
        return e._lap_idx==self.lap and self.mode not in ('done','climb_empty','fly_empty')
    def update(self,e,x,v,b,w,agl,dt,mj):
        t=e._t_s
        xy=np.linalg.norm(b[:2]-e._pad_B_pos[:2]);speed=np.linalg.norm(w)
        def event(s):
            self.mode=s;self.since=t
            self.log.append(dict(s=s,t=t,wh=e._propulsion.energy_Wh,soc=e._soc_pct,agl=agl,x=x.copy().tolist(),xy=xy,speed=speed,stable=self.stable,loaded=e._is_loaded,kg=e._m_payload_kg,delivered=e._total_payload_kg))
        if self.mode=='start':
            assert e._is_loaded and e._hook_weld_id>=0 and e._data.eq_active[e._hook_weld_id]
            self.t0=t;self.pos=b.copy();self.pos[2]=x[2];self.start_agl=agl
            self.top=self.pos+[0.,0.,self.rise];event('up')
        self.high=max(self.high,agl-self.start_agl)
        self.offset=max(self.offset,float(xy));self.peak=max(self.peak,float(e._last_tension_N))
        if agl>1.:self.air+=dt
        if t-self.t0>72.:self.fail='local_timeout'
        if xy>2.5:self.fail='local_displaced'
        if self.mode=='up':
            e._m_eff=e._m_unloaded_kg+min(1.,(t-self.t0)/.8)*e._m_payload_kg
            if np.linalg.norm(x-self.top)<.55 and np.linalg.norm(v)<.6 and self.high>=self.rise-1.:
                event('hold')
        if self.mode=='hold' and t-self.since>=self.pause:
            self.delta=float(np.clip(x[2]-b[2],e._config.sling_length_m-.3,e._config.sling_length_m+1.5))
            event('down')
        if self.mode in ('up','hold'):return self.top,-1.,min(1.81,1.+(t-self.t0)*1.8)
        if agl<2.5:self.contact_mode=True
        target=self.pos.copy();target[2]=e._pad_B_pos[2]+self.delta+.12
        if self.mode=='down' and agl<.38:event('slack')
        if self.mode=='down':return target,(-.8 if agl<2.2 else -1.41),1.2
        target[2]-=.24
        e._m_eff=e._m_loaded_kg-min(1.,(t-self.since)/.6)*e._m_payload_kg
        contact=False
        for c in e._data.contact:
            i,j=c.geom
            if e._model.geom_bodyid[j]==e._bundle_body_id:i,j=j,i
            if e._model.geom_bodyid[i]==e._bundle_body_id and j==e._floor and c.dist<=.001 and c.efc_address>=0:
                contact=True;break
        if self.mode=='slack' and t-self.since>=.75 and speed<=.5 and contact:
            e._data.eq_active[e._hook_weld_id]=0
            e._is_loaded=False;e._m_eff=e._m_unloaded_kg
            event('release')
        if self.mode=='release':
            e._m_eff=e._m_unloaded_kg
            ok=contact and xy<=2.5 and speed<=.5 and not e._is_loaded and not e._data.eq_active[e._hook_weld_id]
            self.stable=self.stable+1 if ok else 0
            if self.stable>=100:
                assert self.air>1 and self.high>=self.rise-1.
                event('done');self.contact_mode=False
                e._phase='LIFT_OFF_B';e._phase_t=0.
                self.mode='climb_empty'
                self.return_log=[];self.clearance=1.e3
                self.return_log.append([self.mode,t,e._soc_pct,e._propulsion.energy_Wh])
                e._hook_dwell_timer=0.;e._hover_trim_xy[:]=0.;e._antiswing.reset()
        return target,-.5,.5

EMPTY='''        elif active_phase=="LIFT_OFF_B" and self.local.mode in ("climb_empty","fly_empty"):
            retry=self.local
            assert not self._is_loaded and not self._data.eq_active[self._hook_weld_id]
            self._m_eff=self._m_unloaded_kg
            if retry.mode=="climb_empty" and self._t_s-retry.return_log[0][1]<retry.delay:
                target_pos=retry.pos.copy()
                self._ref_pos,self._ref_vel,self._ref_acc=_advance_pos_vel(
                    self._ref_pos,self._ref_vel,target_pos,1.,.8,1.,-1.,1.,1.,dt)
            elif retry.mode=="climb_empty":
                target_pos=self._pad_B_pos.copy()
                target_pos[2]+=self._config.sling_length_m+7.5
                self._ref_pos,self._ref_vel,self._ref_acc=_advance_pos_vel(
                    self._ref_pos,self._ref_vel,target_pos,1.,1.,1.,-1.,2.5,2.5,dt)
                if uav_pos[2]>target_pos[2]-.6 and abs(uav_vel[2])<.8:
                    retry.mode="fly_empty";retry.return_log.append([retry.mode,self._t_s,self._soc_pct,self._propulsion.energy_Wh])
                    rev_wps=list(reversed(self._custom_waypoints_xyz)) if self._custom_waypoints_xyz else None
                    self._poly_to_A=_PolylineTracker(rev_wps,self._ref_pos[:2],self._pad_A_pos[:2])
                    self._antiswing.reset(self._ref_pos[:2])
            else:
                retry.clearance=min(retry.clearance,hook_agl)
                if hook_agl<COLLISION_CLEARANCE_M or uav_agl<COLLISION_CLEARANCE_M or any(c.efc_address>=0 and c.dist<=.001 and self._floor in c.geom and self.sling_ids.intersection(c.geom) for c in self._data.contact):
                    self._failure_reason="backhaul_clearance"
                    terminated=True
                    break
                xy,dir_xy,rem,spd=self._poly_to_A.query(self._ref_pos[:2],lookahead_m=11.)
                if rem<4.:
                    xy=self._pad_A_pos[:2]
                    rem=float(np.linalg.norm(xy-self._ref_pos[:2]))
                prog=np.clip(1.-self._ref_pos[0]/self._pad_B_pos[0],0.,1.)
                ref_z=np.interp(prog*self._pad_B_pos[0],self._loaded_s,self._loaded_z)
                local_floor=local_z+self._config.sling_length_m+6.5 if known else -np.inf
                altitude=max(self._pad_A_pos[2]+self._config.sling_length_m+6.5,ref_z,local_floor)
                target_pos=np.array([*xy,altitude])
                self._ref_pos,self._ref_vel,self._ref_acc=_advance_pos_vel(self._ref_pos,self._ref_vel,target_pos,min(v_cruise,10.)*spd,2.6,1.5,-v_dn,v_up,3.,dt,rem_path_m=rem)
                if rem<.35 and np.linalg.norm(uav_pos[:2]-self._pad_A_pos[:2])<3. and np.linalg.norm(uav_vel[:2])<1.2:
                    self._phase="LAND_A";self._phase_t=0.
                    self._land_substage="CLEAR_HOOK";self._hover_trim_xy[:]=0.
                    retry.mode="done";retry.return_log.append([retry.mode,self._t_s,self._soc_pct,self._propulsion.energy_Wh])
            self._cur_target_pos=target_pos
'''
