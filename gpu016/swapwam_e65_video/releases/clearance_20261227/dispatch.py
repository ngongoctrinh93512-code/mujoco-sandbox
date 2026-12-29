"""Conditional, instrumented attempt. Never grant another receipt for returning cargo to pickup."""
from pathlib import Path
import shutil
b=Path('strict');d=Path('dispatch');d.mkdir(exist_ok=True)
assert not (d/'runs').exists()
for f in 'change.py limited.py objective.py touch_fix.py missing.py.txt dock.py topology.py inputs.sha homes.json rig.py test_fix.py fix_env.py'.split():shutil.copyfile(b/f,d/f)
for f in ['static','scenario','cases']:
    if not (d/f).exists():(d/f).symlink_to((b/f).resolve())
p=d/'motion.py';s=Path('local_motion.py').read_text()
def edit(k,a):
    global s
    assert s.count(k)==1,k
    s=s.replace(k,a)
edit('hold\' and t-self.since>=3.','hold\' and t-self.since>=self.pause')
edit('min(2.6,1.+(t-self.t0)*1.8)','min(1.81,1.+(t-self.t0)*1.8)')
edit('else -2.2','else -1.41')
edit("e._phase='DESCEND_HOOK_B';e._phase_t=0.;e._hook_substage='APPROACH_HOVER'", """e._phase='LIFT_OFF_B';e._phase_t=0.
                self.mode='climb_empty'
                self.return_log=[];self.clearance=1.e3
                self.return_log.append([self.mode,t,e._soc_pct,e._propulsion.energy_Wh])""")
edit("return e._lap_idx==self.lap and self.mode!='done'", "return e._lap_idx==self.lap and self.mode not in ('done','climb_empty','fly_empty')")
edit("    return s.replace(key,",'''    i=s.index('        elif active_phase == "LIFT_OFF_B":')
    s=s[:i]+EMPTY+s[i:]
    return s.replace(key,''')
s+="""
EMPTY='''        elif active_phase=="LIFT_OFF_B" and self.local.mode in ("climb_empty","fly_empty"):
            retry=self.local
            assert not self._is_loaded and not self._data.eq_active[self._hook_weld_id]
            self._m_eff=self._m_unloaded_kg
            if retry.mode=="climb_empty":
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
"""
p.write_text(s)
p=d/'fix_env.py';s='import motion\n'+p.read_text()
edit("    scope={}","    s=motion.patch(s)\n    scope={}")
edit("        self._loads=job['loads'][:self.orders]","""        assert self.case=='R0731036316' and self.orders in (2,3)
        self.pause=float(os.environ['PAUSE'])
        assert self.pause in (0.,3.,37.2)
        self._loads=job['loads'][:2]+([73.94] if self.orders==3 else [])""")
edit('        e.light_clear={}',"""        e.local=motion.Motion(3 if self.pause>0. else 0,22.6)
        e.local.pause=self.pause
        e.light_clear={}""")
edit("            if not self.landing:raise RuntimeError('unexpected landing')","""            if not self.landing and e.local.mode!='done':raise RuntimeError('unexpected landing')""")
edit("            if self.book.delivered<self.orders:\n                self.book.use(self.swap_seconds", """            if e.local.mode=='done':
                assert self.book.delivered==2 and self.orders==3
                self.book.failure='attempt_returned'
            elif self.book.delivered<self.orders:
                self.book.use(self.swap_seconds""")
edit('if self.finished and e._soc_pct<20 and self.book.failure:',"if self.finished and e._soc_pct<20 and self.book.failure and not self.landings:")
p.write_text(s)
p=d/'test_fix.py';s=p.read_text()
edit('result=dict(approach_contact','result=dict(attempt={k:v for k,v in vars(e.e.local).items() if k not in ("pos","top")},approach_contact')
p.write_text(s)

