"""Pin the identified engine only. No writes in the environment installation."""
from pathlib import Path
import hashlib,shutil,sys
origin=Path('/data/bamboo_mujoco_sim/zhushan_env')
expected='08e4d4312af138967d5e1d73ea65b45ccb9a57afd7ef112c3d5073c95b088bcd'
match=lambda p:p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==expected
f=next((p for p in [origin/'env_gym.py',origin/'env_gym.py.bak_v24_20261227'] if match(p)),None)
if f is None:raise ValueError('E80 engine unavailable; cannot substitute another regime')
d=Path(sys.argv[1]).absolute()/'zhushan_env'
d.mkdir(parents=True,exist_ok=False)
for x in origin.iterdir():
    if x.name not in ('env_gym.py','__pycache__','datasets','experiments'):(d/x.name).symlink_to(x)
shutil.copyfile(f,d/'env_gym.py')
assert match(d/'env_gym.py')
print(f,'=>',d,flush=True)
