"""Controlled arrival at the release area based on previous sorties only."""
def patch(s):
    def put(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    put('            z_target = max(z_target, z_hist+self._edit[2]*self._fade)', '''            z_target = max(z_target, z_hist+self._edit[2]*self._fade)
            outer_sec,inner_sec,dh20,dh5=self.prior_arrival
            if rem_eff<50.:
                w=max(0.,min(1.,(50.-rem_eff)/20.))
                f=max(0.,min(1.,(rem_eff-5.)/15.))
                arrival_floor=self._pad_A_pos[2]+self._config.sling_length_m+.85+dh5+f*(dh20-dh5)
                z_target+=w*max(0.,arrival_floor-z_target)
            if np.linalg.norm(uav_pos[:2]-self._pad_A_pos[:2])<=5. and self._lap_idx not in self.inner_arrival:
                self.inner_arrival[self._lap_idx]=self._t_s''')
    put('            _az_climb =', '''            if rem_eff<30.:
                approach_cap=max(1.5,min(5.,15./max(1.,outer_sec)))
                v_xy_ca=min(v_xy_ca,approach_cap+.60*max(0.,rem_eff-20.))
            _az_climb =''')
    put('self._hold_until = self._phase_t + self._extra_hold','''t0=self.inner_arrival.get(self._lap_idx,self._t_s)
                        remain=max(0.,pad_bundle_agl-.35)
                        descend=max(0.,remain-1.85)/2.2+min(1.85,remain)/.8+.65
                        extra=max(0.,self.prior_arrival[1]-(self._t_s-t0)-descend)
                        self.wait_log.append([self._lap_idx,t0,self._t_s,remain,descend,extra])
                        self._hold_until = self._phase_t+extra''')
    return s
