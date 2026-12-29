"""Isolated controller probe. Fixed exogenous jobs, no retrospective manifest and no replacement of the shared engine."""
from pathlib import Path
import csv,json,sys,shutil,os,hashlib
base=Path('/data/swapwam_e65_video/releases')
Q=base/'mission_20261227/policy'
A=base/'approach_20261227/work'
B=base/'rigging_20261227/work'
C=base/'clearance_20261227'
s=C/'runtime/damped'
dst=Path(sys.argv[1]);dst.mkdir(mode=0o700)
for f in ['cases','scenario','static']:(dst/f).symlink_to(Q/f)
for b,names in [(Q,'rules.py perception.py mission.py rules.json lines.json pool.json'),(A,'target.py faircheck.py local_motion.py'),(B,'contract.py shift69.py'),(C,'benchmark70.py'),(s,'change.py dock.py limited.py missing.py.txt objective.py rig.py topology.py touch_fix.py')]:
    for name in names.split():shutil.copyfile(b/name,dst/name)
src=(s/'fix_env.py').read_text()
assert "if self.near and leg==1:v=self.caps['loaded']" not in src
assert src.count("self._loads=job['loads'][:self.orders]")==1
src=src.replace("self._loads=job['loads'][:self.orders]","self._loads=self._planned_loads()").replace('5.<=k<=100.', '5.<=k<=93.4')
# Do not import any diagnostic jobs. Fixed Mission seed controls the workload.
assert 'loads\']' not in src
(dst/'plant.py').write_text(src)
for name in ['fair71.py','run_fair.py']:shutil.copyfile(Path(__file__).with_name(name),dst/name)
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
(dst/'frozen.sha').write_text(''.join(digest(p)+'  '+p.name+'\n' for p in sorted(dst.iterdir()) if p.is_file()))

