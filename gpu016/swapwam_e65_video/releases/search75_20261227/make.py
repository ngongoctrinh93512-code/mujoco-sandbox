import os,shutil,hashlib
from pathlib import Path
src=Path('base');d=Path('test');d.mkdir()
for p in src.iterdir():
    if p.is_symlink():(d/p.name).symlink_to(p.resolve())
    elif p.is_file():shutil.copyfile(p,d/p.name)
for f in ['field.py','look.py','study.py','protocol.md']:shutil.copyfile(f,d/f)
p=d/'fix_env.py';s='import field\n'+p.read_text()
for k,v in [('    scope={}','    s=field.patch(s)\n    scope={}'),('        self.home=dock.pad','        field.pads(out,meta)\n        self.home=dock.pad'),('        e.heading73=[];','        e.survey=None;e.scene75={};e.stage75=lambda:field.install(e,*self.setting,engine.mujoco)\n        e.heading73=[];')]:
    assert s.count(k)==1
    s=s.replace(k,v)
p.write_text(s)
(d/'frozen.sha').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in sorted(d.iterdir()) if f.is_file()))
