from pathlib import Path
import hashlib,os
B=Path(os.environ.get('BASE66','/data/swapwam_e65_video/releases/mission_20261227/policy')).resolve()
os.chdir(Path(__file__).resolve().parent)
s=(B/'plant.py').read_text()
assert hashlib.sha256(s.encode()).hexdigest()=='ea4ffb80ad3f64f394a57abec7c3f76ae5c29925f7bc6ff25bab74c607c9db8f'
for name in ['mission.py','change.py','touch_fix.py','limited.py','objective.py','perception.py','dock.py','topology.py','missing.py.txt','rules.py','rules.json','lines.json','pool.json','cases','scenario','static']:
    p=Path(name)
    if not p.exists():p.symlink_to(B/name)
    assert p.resolve()==B/name and p.exists()
s='import local_motion\n'+s.replace('s=touch_fix.patch(dock.patch(s))','s=local_motion.patch(touch_fix.patch(dock.patch(s)))').replace('e.support=0.', 'e.local=local_motion.Motion();e.support=0.')
Path('plant.py').write_text(s)
