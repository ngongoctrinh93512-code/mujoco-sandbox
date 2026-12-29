from pathlib import Path
import shutil
b=Path('stand');d=Path('timed');d.mkdir(exist_ok=True)
assert not (d/'pilot').exists()
for f in list(b.glob('*.py'))+[b/'homes.json',b/'missing.py.txt',b/'inputs.sha']:shutil.copyfile(f,d/f.name)
for f in ['static','scenario','cases']:
    if not (d/f).exists():(d/f).symlink_to((b/f).resolve())
p=d/'rig.py';s=p.read_text()
def put(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
put('-.8 if tr["lower"] else -1.7','(-.28 if hook_tip_pos[2]-self._pad_B_pos[2]-self.rack_z<.7 else -.8) if tr["lower"] else -1.7')
put('                self.mass_log[-1].update(tr)','''                self.mass_log[-1].update(tr)
                self.support_clock=tr["first"][0]
                self.firm=0''')
put('        put(anchor, SUPPORT+anchor)',"""        put(anchor, SUPPORT+anchor)
        put('                if self._hook_dwell_timer >= dwell_req and tip_horiz<.30 and tip_dz<.50 and np.linalg.norm(hook_tip_vel)<.80:', '''                valid=tip_horiz<.30 and tip_dz<.50 and np.linalg.norm(hook_tip_vel)<.80
                if self._lap_idx>1:
                    assert self.support_clock is not None and self.return_mass==0.
                    self.firm=self.firm+1 if valid else 0
                    ready=self._t_s-self.support_clock>=16.9 and self.firm>=100
                else:ready=self._hook_dwell_timer>=dwell_req
                if ready and valid:''')""")
p.write_text(s)

