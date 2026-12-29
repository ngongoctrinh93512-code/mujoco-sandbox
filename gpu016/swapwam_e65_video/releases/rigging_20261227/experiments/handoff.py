"""One-order contact protocol test only, no formal benchmark."""
from pathlib import Path
import shutil
d=Path('gentle');d.mkdir(exist_ok=True);b=Path('both')
assert not (d/'continuous').exists()
for f in 'change.py limited.py objective.py touch_fix.py missing.py.txt dock.py topology.py inputs.sha homes.json rig.py test_fix.py fix_env.py protocol.md audit.csv launch.py'.split():shutil.copyfile(b/f,d/f)
for f in 'static scenario cases'.split():
    if not (d/f).exists():(d/f).symlink_to((b/f).resolve())
p=d/'rig.py'
s=p.read_text()
s=s[:s.index("        put('            if self._land_substage")]+'''        i=s.index('            if self._land_substage=="CLEAR_HOOK":')
        j=s.index('                    self._success = True',i)
        branch="""            if self.return_mass:
                if self._handoff_start is None:
                    self._handoff_start=self._t_s
                xy=np.linalg.norm(hook_tip_pos[:2]-self._pad_B_pos[:2])
                speed=np.linalg.norm(hook_tip_vel)
                if not self._handoff_lower and xy<1.2 and speed<1. and np.linalg.norm(uav_vel)<.5:
                    self._handoff_lower=True
                target_pos=self._pad_B_pos.copy()
                target_pos[2]+=self._config.sling_length_m+(.12 if self._handoff_lower else 2.)
                self._cur_target_pos=target_pos
                self._ref_pos,self._ref_vel,self._ref_acc=_advance_pos_vel(
                    self._ref_pos,self._ref_vel,target_pos,2.,1.2,1.5,(-.32 if self._handoff_lower else -1.5),1.,2.,dt)
                if self.hook_landed(self):
                    if self.contact_first is None:self.contact_first=[self._t_s,xy,speed]
                    good=xy<=2.5 and speed<=.5 and self._handoff_lower
                else:good=False
                self._handoff_ticks=self._handoff_ticks+1 if good else 0
                if self._handoff_ticks>=100:
                    self.mass_change(self,False,"land",mujoco)
                    self.mass_log[-1].update(ticks=self._handoff_ticks,first=self.contact_first,elapsed=self._t_s-self._handoff_start)
                elif self._t_s-self._handoff_start>=30.:
                    self._failure_reason="handoff_timeout"
                    truncated=True
                    break
            else:
"""
        k=s.index('        # ---------------- AntiSwing',j)
        s=s[:i]+branch+''.join('    '+line for line in s[i:k].splitlines(keepends=True))+s[k:]
'''+s[s.index("        put('m_eff_kg"):]
p.write_text(s)
p=d/'fix_env.py';p.write_text(p.read_text().replace('        e.mass_log=[];', '        e._handoff_start=None;e.contact_first=None;e._handoff_ticks=0;e._handoff_lower=False\n        e.mass_log=[];'))
p=d/'test_fix.py';p.write_text(p.read_text().replace('result=dict(mass_log','result=dict(handoff=[e.e._handoff_ticks,e.e.contact_first,e.e._handoff_lower],mass_log'))

