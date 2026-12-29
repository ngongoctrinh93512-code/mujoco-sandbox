from pathlib import Path
import shutil
d=Path('descent');d.mkdir(exist_ok=True)
assert not (d/'continuous').exists()
b=Path('both')
for f in 'change.py limited.py objective.py touch_fix.py missing.py.txt dock.py topology.py inputs.sha homes.json rig.py audit.csv'.split():
    shutil.copyfile(b/f,d/f)
for f in 'static scenario cases'.split():
    p=d/f
    if not p.exists():p.symlink_to((b/f).resolve())
    assert p.resolve()==(b/f).resolve()
for f in ['unload.json','unload.py']:shutil.copyfile(f,d/f)
(d/'protocol.md').write_text((b/'protocol.md').read_text()+Path('descent.md').read_text())
def write(path,edits):
    s=(b/path).read_text()
    for a,z in edits:
        assert s.count(a)==1,a
        s=s.replace(a,z)
    (d/path).write_text(s)
write('launch.py',[("'protocol.md'","'protocol.md','unload.json'")])
write('fix_env.py',[('    scope={}','    import unload\n    s=unload.patch(s)\n    scope={}'),('        e.mass_log=[];',"""        e.prior_arrival=json.loads((P/'unload.json').read_text())[self.case]
        e.inner_arrival={};e.wait_log=[]
        e.mass_log=[];""")])
write('test_fix.py',[('result=dict(mass_log','result=dict(prior=e.e.prior_arrival,wait_log=e.e.wait_log,mass_log')])
