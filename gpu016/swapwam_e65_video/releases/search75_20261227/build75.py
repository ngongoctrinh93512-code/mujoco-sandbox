from pathlib import Path
import shutil,subprocess,sys,hashlib
root=Path(__file__).resolve().parent
src=Path('/data/swapwam_e65_video/releases/rate_20261227')
d=Path(sys.argv[1])
subprocess.run([sys.executable,'-Bu',str(src/'build73.py'),str(d)],check=True)
assert (d/'frozen.sha').read_bytes()==(src/'fair/frozen.sha').read_bytes()
for f in ['look.py','shift75.py','trial75.py']:shutil.copyfile(root/f,d/f)
s=(root/'field.py').read_text()
assert 'assert e._lap_idx==2' in s
s=s.replace('assert e._lap_idx==2','assert e._lap_idx==1').replace('v_xy_cb=6.','v_xy_cb=self.pace75')
s=s[:s.index("    edit('            self._stage_next_bundle")] + s[s.index("    edit('            end_B_xy"):]
(d/'field.py').write_text(s)
p=d/'plant.py';s='import field\n'+p.read_text()
for a,b in [('    scope={}','    s=field.patch(s)\n    scope={}'),('        self.home=dock.pad','        field.pads(out,meta)\n        self.home=dock.pad'),('        self._route();self._picture()', '''        e.pace75=self.pace75
        field.install(e,self.where75,self.rule75,engine.mujoco)
        self._route();self._picture()''')]:
    assert s.count(a)==1,a
    s=s.replace(a,b)
p.write_text(s)
(d/'ready.sha').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in sorted(d.iterdir()) if f.is_file()))
