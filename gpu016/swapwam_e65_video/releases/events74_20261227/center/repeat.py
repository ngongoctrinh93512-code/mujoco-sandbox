"""Judge-side disturbance before release. Keep the weld and the dynamics, no second delivery."""
import numpy as np
class ReSeat:
    def __init__(self,lap,mode,seconds,rise,gap):
        if mode not in ('none','lift','rest') or not 1<=lap<=8 or not 0<rise<=12 or not 6<=seconds<=55 or not 1.5<=gap<=9:
            raise ValueError('bad stress specification')
        self.lap=lap;self.kind=mode;self.duration=seconds;self.rise=rise;self.gap=gap
        self.state='ready';self.events=[];self.samples=[];self.fail='';self.contact_ticks=0
        self.air=0.;self.max_pos=0.;self.max_speed=0.;self.max_height=0.
    def active(self,e):
        return self.kind!='none' and self.lap==e._lap_idx and self.state!='done'
    def advance(self,e,x,v,b,w,agl,dt):
        t=e._t_s
        assert e._is_loaded and e._hook_weld_id>=0 and e._data.eq_active[e._hook_weld_id]
        off=float(np.linalg.norm(b[:2]-e._pad_A_pos[:2]));speed=float(np.linalg.norm(w))
        contact=False
        for c in e._data.contact:
            i,j=c.geom
            if e._model.geom_bodyid[j]==e._bundle_body_id:i,j=j,i
            if e._model.geom_bodyid[i]==e._bundle_body_id and j==e._floor and c.dist<=.001 and c.efc_address>=0:
                contact=True;break
        if contact and off<=2.5 and speed<=.5:self.contact_ticks+=1
        else:self.contact_ticks=0
        def mark(name):
            self.state=name;self.since=t
            self.events.append([name,t,e._soc_pct,e._propulsion.energy_Wh,off,speed,agl,self.contact_ticks,e._total_payload_kg])
        if self.state=='ready':
            self.start=t;self.pad=e._pad_A_pos.copy();self.pad[2]+=e._uav_to_bundle_dz-.12
            self.anchor=self.pad.copy()
            mark('support')
        self.max_pos=max(self.max_pos,off);self.max_speed=max(self.max_speed,speed)
        self.max_height=max(self.max_height,float(agl))
        if agl>.65 and not contact:self.air+=dt
        if t-self.start>self.duration+self.gap+15:self.fail='event_timeout'
        if off>2.5:self.fail='event_offset'
        if not self.samples or t-self.samples[-1][0]>=.0999:
            self.samples.append([t,*x,*v,*b,*w,e._last_tension_N,e._soc_pct,e._propulsion.energy_Wh,int(contact),int(e._is_loaded)])
        def slack():
            e._m_eff=e._m_loaded_kg-min(1.,(t-self.start)/.6)*e._m_payload_kg
            return self.pad,1.,.8,.8,-.5,.5,1.5
        if self.state=='support':
            if self.contact_ticks<100 or t-self.start<self.gap:return slack()
            self.anchor[:2]=e._pad_A_pos[:2]
            self.anchor[2]=x[2]+self.rise
            self.top_t=t;mark('up' if self.kind=='lift' else 'wait')
        if self.state=='wait':
            if t-self.top_t>=self.duration and self.contact_ticks>=100:mark('done')
            return slack()
        if self.state=='up':
            e._m_eff=e._m_unloaded_kg+min(1.,(t-self.top_t)/.8)*e._m_payload_kg
            if agl>=max(.7,self.rise-.8) and np.linalg.norm(x-self.anchor)<.6 and abs(v[2])<.65:mark('hold')
        if self.state=='hold' and t-self.top_t>=self.duration-self.rise/1.6-.75:
            e._uav_to_bundle_dz=float(np.clip(x[2]-b[2],e._config.sling_length_m-.3,e._config.sling_length_m+1.5))
            mark('down')
        if self.state in ('up','hold'):return self.anchor,1.,1.,1.,-1.,min(2.,1.+(t-self.top_t)*1.8),2.5
        e._m_eff=e._m_loaded_kg
        target=self.anchor.copy();target[2]=e._pad_A_pos[2]+e._uav_to_bundle_dz+.12
        if agl<.38:mark('done')
        return target,1.,1.,1.,(-.8 if agl<2.2 else -1.6),1.2,2.5
def patch(s):
    key='            else:  # DWELL_RELEASE'
    assert s.count(key)==1
    return s.replace(key,'''            elif self.reseat.active(self):
                assert self._settle_substage=="DWELL_RELEASE"
                target_pos,*rates=self.reseat.advance(self,uav_pos,uav_vel,bundle_pos,bundle_vel,pad_bundle_agl,dt)
                self._cur_target_pos=target_pos
                self._ref_pos,self._ref_vel,self._ref_acc=_advance_pos_vel(
                    self._ref_pos,self._ref_vel,target_pos,*rates,dt)
                if self.reseat.fail:
                    self._failure_reason=self.reseat.fail
                    terminated=True
                    break
                if self.reseat.state=="done":
                    self._phase_t=0.
                    self._release_dwell_timer=0.
                    self._stable_ticks=0
                    self._m_eff_release_start=self._m_loaded_kg
                    if self.reseat.kind=="rest":self._phase_t=.6
            else:  # DWELL_RELEASE''')
