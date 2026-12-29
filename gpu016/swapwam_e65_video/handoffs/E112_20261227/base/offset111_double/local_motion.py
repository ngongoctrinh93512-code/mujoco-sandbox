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
    return s.replace(key,'if active_phase=="SETTLE_RELEASE_A" or (active_phase=="LIFT_OFF_B" and self.local.contact_mode):\n                last_int')
class Motion:
    def __init__(self,lap=0,rise=5.):
        if not isinstance(lap,int) or lap<0 or not 3<=rise<=26:raise ValueError('invalid event')
        self.lap=lap;self.rise=rise
        self.mode='start';self.contact_mode=False;self.stable=0;self.fail=''
        self.log=[];self.high=0.;self.offset=0.;self.peak=0.;self.air=0.
    def pending(self,e):
        return e._lap_idx==self.lap and self.mode!='done'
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
        if self.mode=='hold' and t-self.since>=3.:
            self.delta=float(np.clip(x[2]-b[2],e._config.sling_length_m-.3,e._config.sling_length_m+1.5))
            event('down')
        if self.mode in ('up','hold'):return self.top,-1.,min(2.6,1.+(t-self.t0)*1.8)
        if agl<2.5:self.contact_mode=True
        target=self.pos.copy();target[2]=e._pad_B_pos[2]+self.delta+.12
        if self.mode=='down' and agl<.38:event('slack')
        if self.mode=='down':return target,(-.8 if agl<2.2 else -2.2),1.2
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
                e._phase='DESCEND_HOOK_B';e._phase_t=0.;e._hook_substage='APPROACH_HOVER'
                e._hook_dwell_timer=0.;e._hover_trim_xy[:]=0.;e._antiswing.reset()
        return target,-.5,.5
