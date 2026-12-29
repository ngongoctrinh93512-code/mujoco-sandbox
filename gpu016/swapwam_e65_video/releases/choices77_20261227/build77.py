from pathlib import Path
import shutil,hashlib,sys,os
src=Path('runtime/wide');d=Path('pair');d.mkdir()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
base=Path('/data/swapwam_e65_video/releases/extent76_20261227')
for row in (base/'wide/wide.sha').read_text().splitlines():
    h,n=row.split('  ');assert sha(src/n)==h;shutil.copyfile(src/n,d/n)
for n in ('static','scenario','cases'):(d/n).symlink_to((src/n).resolve(strict=True))
p=d/'field.py';s=p.read_text();q=Path('runtime/shaped/field.py').read_text()
patch=q[q.index('    anchor="            self._ref_pos'):q.rindex('    return s\n')]
assert s.count('    return s\n')==1 and patch.count('if looking and survey.index!=-1:')==1
s=s.replace('    return s\n',patch.replace('if looking and survey.index!=-1:', 'if self.shaping77 and looking and survey.index!=-1:')+'    return s\n')
p.write_text(s)
def replace(p,a,b):
 s=p.read_text();assert s.count(a)==1,a;p.write_text(s.replace(a,b))
replace(d/'rig.py','sling_length_m=(8. if self.near else 16.3)','sling_length_m=(8. if self.near else self.rope77)')
replace(d/'plant.py','((8. if e.near else 16.3)','((8. if e.near else self.rope77)')
replace(d/'plant.py','        e.reset(seed=seed)','        e.rope77=self.rope77;e.shaping77=self.shaping77\n        e.reset(seed=seed)')
for n in ['run77.py','shift77.py','protocol.md']:shutil.copyfile(n,d/n)
(d/'frozen.sha').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(d.iterdir()) if f.is_file()))
