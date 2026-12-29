from pathlib import Path
import shutil
b=Path('damped');d=Path('speed');d.mkdir()
for f in list(b.glob('*.py'))+[b/k for k in ['homes.json','inputs.sha','missing.py.txt','audit.csv','protocol.md']]:
    if not f.name.startswith('stress'):shutil.copyfile(f,d/f.name)
for k in ['static','scenario','cases']:(d/k).symlink_to((b/k).resolve())
p=d/'protocol.md';p.write_text(p.read_text()+Path('speed.md').read_text())
p=d/'fix_env.py';s=p.read_text()
needle='        e.set_live_params(v_cruise_ms=float(v))'
assert s.count(needle)==1
p.write_text(s.replace(needle,"        if self.near and leg==1:v=self.caps['loaded']\n"+needle))
p=d/'launch.py';p.write_text(p.read_text().replace('bad=[]','jobs=jobs[:10]\nbad=[]'))

