from pathlib import Path
import shutil
b=Path('guided');d=Path('align');d.mkdir()
for f in list(b.glob('*.py'))+[b/k for k in ['homes.json','inputs.sha','missing.py.txt','audit.csv','protocol.md']]:
    if not f.name.startswith('stress'):shutil.copyfile(f,d/f.name)
for k in ['static','scenario','cases']:(d/k).symlink_to((b/k).resolve())
p=d/'protocol.md';p.write_text(p.read_text()+Path('align.md').read_text())
p=d/'fix_env.py';s=p.read_text()
needle='                climb_left=self._pad_A_pos'
assert s.count(needle)==1
p.write_text(s.replace(needle,'''                if self._lap_idx>1:
                    v_xy_cb=min(v_xy_cb,float(np.sqrt(.36+2.4*max(0.,rem_eff))))
'''+needle))
p=d/'launch.py'
p.write_text(p.read_text().replace('jobs=sorted(jobs','''sel="R4727752162 R4319249074 R6259961758 R7262997476 R6148041709 R0920805707 R2931795831 R2046417580 R1300193718 R4230349578".split()
jobs=[j for j in jobs if j['rid'] in sel]
assert len(jobs)==10
jobs=sorted(jobs'''))

