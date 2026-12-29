"""Three reference speeds paired at fixed placement. One post-hoc wide turn from the real track."""
from pathlib import Path
import shutil,hashlib
from sys import argv
d=Path('detour');d.mkdir()
src=Path(argv[1])
base=Path('/data/swapwam_e65_video/releases/search75_20261227')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for row in (base/'guard/strict.sha').read_text().splitlines():
 h,name=row.split('  ')
 assert sha(src/name)==h
 shutil.copyfile(src/name,d/name)
for name in ['scenario','cases','static']:(d/name).symlink_to((src/name).resolve(strict=True))
for name in ('extent76.py','east32.npy'):shutil.copyfile(Path('extent')/name,d/name)
p=d/'fix_env.py';s=p.read_text()
assert s.count('        field.pads(out,meta)')==s.count('        half=(meta')==1
s='import extent76\n'+s.replace('        field.pads(out,meta)','        extent76.apply(out,meta)\n        field.pads(out,meta)').replace('        half=(meta','        extent76.validate(out,meta)\n        half=(meta')
p.write_text(s)
p=d/'field.py';s=p.read_text()
a="        if rule=='static':e.survey.plan=e.survey.plan[:1]"
assert s.count(a)==1
p.write_text(s.replace(a,a+"""
        if e.detour:
            assert rule=='plus'
            e.survey.plan=np.vstack((e.survey.plan[:1],np.array([[45.25,32.32,49.],[44.,3.,49.]])+e.survey.prev,e.survey.plan[2:]))"""))
p=d/'study.py';s=p.read_text()
s=s[:s.index('modes=')]+"""modes=[('right',rule,pace) for rule in ('plus','turn') for pace in (3.,4.5,6.)]
"""+s[s.index('out=Path'):]
s=s.replace("env.setting=(where,rule)","env.e.detour=rule=='turn';env.setting=(where,'plus' if rule=='turn' else rule)")
assert 'env.e.detour' in s
s=s.replace('data=dict(pace=pace,','data=dict(ncol=int(e._model.hfield_ncol[0]),turn=e.detour,pace=pace,')
p.write_text(s)
(d/'frozen.sha').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(d.iterdir()) if f.is_file()))
