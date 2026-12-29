"""Build a separate variant with a terminal approach clearance guard. Never alter a running plant."""
from pathlib import Path
import shutil,sys,hashlib
d=Path(sys.argv[1]);d.mkdir()
for f in Path('fair').iterdir():
    if f.is_symlink():(d/f.name).symlink_to(f.resolve())
    elif f.name.endswith(('.py','.txt')) or f.name in ('pool.json','lines.json','rules.json'):shutil.copyfile(f,d/f.name)
p=d/'plant.py';s=p.read_text()
point='                    break\n        if active_phase=="CLIMB_CRUISE_TO_A" and self._is_loaded:'
assert s.count(point)==1
p.write_text(s.replace(point,'''                    break
            if ar[4]>0 or ar[1]>0:
                self._failure_reason="approach_clearance"
                terminated=True
                break
        if active_phase=="CLIMB_CRUISE_TO_A" and self._is_loaded:'''))
p=d/'shift75.py';s=p.read_text().replace('E75-single','E75-strict').replace('approaches=self.e.approaches','approaches=self.e.approaches,clearance=self.e.contact70')
p.write_text(s)
(d/'strict.sha').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in sorted(d.iterdir()) if f.is_file()))
