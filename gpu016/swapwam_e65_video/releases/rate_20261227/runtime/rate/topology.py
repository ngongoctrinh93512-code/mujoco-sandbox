"""E66 immutable-source adaptation of the E65 local tracking loop."""
import numpy as np
def patch(s):
    def replace(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    # The actual launch region can be near the pickup. Do not invent an empty crossing.
    replace('if active_phase in ("LIFT_OFF_B","DESCEND_HOOK_B") else self._pad_A_pos[2]',
        'if active_phase in ("LIFT_OFF_B","DESCEND_HOOK_B") or self.near and active_phase in ("TAKEOFF_A","LAND_A") else self._pad_A_pos[2]')
    replace('elif active_phase in ("TAKEOFF_A", "RECLIMB_A"):', '''elif self.near and active_phase=="TAKEOFF_A":
            target_pos = self.home.copy()
            target_pos[2] += float(self._config.sling_length_m)+2.5
            self._cur_target_pos = target_pos
            self._ref_pos,self._ref_vel,self._ref_acc=_advance_pos_vel(
                self._ref_pos,self._ref_vel,target_pos,2.,1.5,1.5,-v_dn,v_up,3.,dt)
            if uav_pos[2]>=target_pos[2]-.65 and abs(uav_vel[2])<1.:
                self._phase="DESCEND_HOOK_B"
                self._phase_t=0.
                self._hook_substage="APPROACH_HOVER"
                self._hook_dwell_timer=0.
        elif active_phase in ("TAKEOFF_A", "RECLIMB_A"):''')
    replace('dwell_req = hook_first_s if self._lap_idx == 1 else hook_repeat_s',
        'dwell_req = (self.first_wait if self.near else hook_first_s) if self._lap_idx == 1 else hook_repeat_s')
    # The dropped object remains at A while we travel back. Its coordinates must never redirect the return.
    replace('end_B_xy = bundle_pos[:2].copy() if rem_path_m < 6.0 else self._poly_to_B.end_xy',
        'end_B_xy = bundle_pos[:2].copy() if rem_path_m < 6.0 and not self.returning else self._poly_to_B.end_xy')
    replace('self._phase = "DESCEND_HOOK_B"', 'self._phase = "LAND_A" if self.finish_return else "DESCEND_HOOK_B"')
    a=s.index('        elif active_phase == "LAND_A":')
    b=s.index('        # ---------------- AntiSwing',a)
    part=s[a:b].replace('self._pad_A_pos','self.home')
    part=part.replace('if observed_range < 1.25 and abs(uav_vel[2]) < 0.35', 'if (not self.near or np.linalg.norm(uav_err_xy)<1.) and observed_range < 1.25 and abs(uav_vel[2]) < 0.35')
    s=s[:a]+part+s[b:]
    # In near mode, staging follows, rather than precedes, the mandatory return flight.
    a=s.index('            self._poly_to_B = _PolylineTracker(')
    b=s.index('            self._lap_start_t',a)
    s=s[:a]+'            if not self.near:\n'+''.join('    '+l for l in s[a:b].splitlines(keepends=True))+s[b:]
    return s

def start(e,near,engine,first_wait):
    e.near=near;e.returning=False;e.finish_return=False
    e.home=e._pad_A_pos.copy();e.first_wait=float(first_wait)
    if near:
        e.home=e._pad_B_pos.copy()
        e.home[0]-=3.12
        assert not e.include_arming and e._phase=='TAKEOFF_A'
        alt=e._uav_spawn_qpos[2]-e._pad_A_pos[2]
        e._uav_spawn_qpos[:3]=e.home+[0.,0.,alt]
        e._data.qpos[e._uav_qpos_adr:e._uav_qpos_adr+7]=e._uav_spawn_qpos
        engine.mujoco.mj_forward(e._model,e._data)
        e._ref_pos=e._get_uav_state()[0].copy()
        e._cur_target_pos=e.home.copy()
        e._rc_pos_xyz=e.home+[0.,0.,1.6]
        # Invalidate pre-move readings until the engine produces an update at B.
        e._last_radar_locked=False

def go_home(e):
    assert e.near and e._pending_lap_decision and not e._is_loaded and not e.returning
    e.returning=True
    e._pending_lap_decision=False
    e._phase='RECLIMB_A'
    e._phase_t=0.
    e._antiswing.reset()
    e._edit[:]=0.
    assert not e._next_bundle_needed

def near_decision(e,landing,kg,heavy):
    assert e.returning and e._phase=='CRUISE_TO_B' and not e._is_loaded
    assert np.linalg.norm(e._get_uav_state()[0][:2]-e.home[:2])<=15.
    # Keep current path, time and momentum. Prepare cargo only after continue.
    e.finish_return=bool(landing)
    if not landing:
        assert e._lap_idx<e.max_laps
        e._apply_payload_mass(float(kg))
        e._custom_waypoints_xyz=list(reversed(heavy))
        e._next_bundle_needed=True
        e.returning=False
    e._pending_lap_decision=False
    e._hover_trim_xy[:]=0.
    e._land_substage='CLEAR_HOOK';e._land_calm_timer=0.

