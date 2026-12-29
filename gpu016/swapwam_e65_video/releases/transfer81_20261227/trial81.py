"""Only alter the E81 isolated experimental controller; all interventions log the causal trigger time."""
def patch(s):
    def sub(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    a='            self._ref_pos, self._ref_vel, self._ref_acc = _advance_pos_vel(\n                self._ref_pos, self._ref_vel, target_pos, v_xy_ca,'
    sub(a,'''            if self.audit81.profile=='pace':
                gap81=float(np.linalg.norm(uav_pos[:2]-self._pad_A_pos[:2]))
                if gap81<140.:
                    excess81=max(1.,float(uav_pos[2]-self._pad_A_pos[2])-self._config.sling_length_m-1.)
                    cap81=max(3.,.90*v_dn*gap81/excess81)
                    if v_xy_ca>cap81:
                        if not self.audit81.trace81:self.audit81.trace81.append([self._t_s,'pace',gap81,excess81,v_xy_ca,cap81])
                        v_xy_ca-=min(1.,(140.-gap81)/40.)*(v_xy_ca-cap81)
'''+a)
    a='                z_touch = pad_A_gz + self._uav_to_bundle_dz + 0.12'
    sub(a,a+'''
                if self.audit81.profile=='unload':
                    if pad_bundle_agl<1.1 and abs(uav_vel[2])<.35 and self._last_tension_N>0.5*self._m_payload_kg*9.81:
                        if not self.audit81.lower:self.audit81.trace81.append([self._t_s,'start',pad_bundle_agl,self._last_tension_N])
                        self.audit81.lower=min(.35,self.audit81.lower+.18*dt)
                    z_touch-=self.audit81.lower''')
    sub('                if pad_bundle_agl < 0.38 or self._phase_t >= 11.0:', '''                allow81=pad_bundle_agl<.38 or self._phase_t>=11.
                if self.audit81.profile=='unload':
                    self.audit81.timer=self.audit81.timer+dt if pad_bundle_agl<.85 and self._last_tension_N<=.50*self._m_payload_kg*9.81 else 0.
                    allow81=pad_bundle_agl<.38 or self.audit81.timer>=.20
                    if allow81 and pad_bundle_agl>=.38:self.audit81.trace81.append([self._t_s,'transfer',pad_bundle_agl,self._last_tension_N])
                    if self._phase_t>=11. and not allow81:
                        self._failure_reason='load_transfer_timeout'
                        truncated=True
                        break
                if allow81:''')
    a='                self._release_dwell_timer += dt'
    sub(a,a+'''
                if self.audit81.profile=='unload' and self._is_loaded:
                    self.audit81.loose=self.audit81.loose+dt if self._last_tension_N<.5*self._m_payload_kg*9.81 else 0.
                    if self._release_dwell_timer>=release_s and self.audit81.loose<.3:
                        self.audit81.trace81.append([self._t_s,'tension',self.audit81.loose,self._last_tension_N])
                        self._failure_reason='load_tension_unconfirmed'
                        truncated=True
                        break''')
    return s
