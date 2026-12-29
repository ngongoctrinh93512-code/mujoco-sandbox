"""Ridge with a descent gate based on the pendulum amplitude."""
from pathlib import Path
import sys,shutil
b=Path('ridge');d=Path('settle')
d.mkdir(exist_ok=True)
assert not (d/'continuous').exists()
for f in 'change.py limited.py objective.py touch_fix.py missing.py.txt dock.py topology.py inputs.sha homes.json rig.py test_fix.py fix_env.py protocol.md audit.csv launch.py'.split():shutil.copyfile(b/f,d/f)
for f in 'static scenario cases'.split():
    if not (d/f).exists():(d/f).symlink_to((b/f).resolve())
p=d/'fix_env.py';s=p.read_text();assert s.count('    scope={}')==1
p.write_text(s.replace('    scope={}',"""    put('if self._hook_substage == "APPROACH_HOVER":', '''if self._hook_substage == "APPROACH_HOVER":
                swing_arm=hook_tip_pos[:2]-hook_top_pos[:2]
                swing_speed=hook_tip_vel[:2]-hook_top_vel[:2]
                amplitude=float(np.sqrt(swing_arm@swing_arm+(self._config.sling_length_m/9.81)*(swing_speed@swing_speed)))
                self._hook_bias_xy[:]=0.
                if self._phase_t>8. and np.linalg.norm(uav_pos[:2]-bundle_attach_pos[:2])<2.1:
                    self._hook_dwell_timer+=dt
                if self._hook_dwell_timer>=dwell_req+8. or self._phase_t>16.+dwell_req:
                    self._failure_reason="alignment_timeout"
                    truncated=True
                    break''')
    put('float(bundle_attach_pos[2]) + float(self._config.sling_length_m) + 2.0,','float(bundle_attach_pos[2]) + float(self._config.sling_length_m) + (5. if amplitude>3. else 2.),')
    put('or self._phase_t > 3.5:', 'or self._phase_t > 3.5:\\n                    if amplitude<3.0 and h_err<1.5 and np.linalg.norm(uav_vel[:2])<1.:\\n                        self._hook_substage="ALIGN_DWELL"')
    put('self._hook_substage = "ALIGN_DWELL"', 'self._uav_to_hook_dz=float(self._config.sling_length_m)+.4')
    scope={}"""))

