"""Recreate both CPU tests in a clean private work directory."""
from pathlib import Path
import os,sys,subprocess,shutil,hashlib
r=Path(__file__).resolve().parent
b=Path('/data/swapwam_e65_video/releases')
e=b/'search75_20261227'
d=Path(sys.argv[1]).resolve();d.mkdir(mode=0o700);os.chdir(d)
def check(folder,ref):
    for line in ref.read_text().splitlines():
        h,n=line.split('  ')
        assert hashlib.sha256((folder/n).read_bytes()).hexdigest()==h,n
def call(p,*args):
    subprocess.run([sys.executable,'-Bu',str(p),*args],check=True)
Path('extent').mkdir()
for name in ['extent76.py','east32.npy']:shutil.copyfile(r/'extent'/name,'extent/'+name)
call(r/'extend.py')
check(Path('wide'),r/'wide/wide.sha')
base=d/'base';shutil.copytree(b/'rate_20261227/runtime/rate',base)
for k in ['cases','static']:(base/k).symlink_to(b/'mission_20261227/policy'/k)
(base/'scenario').symlink_to(b/'clearance_20261227/runtime/scenario')
for f in ['field.py','study.py','look.py','repeat.py','protocol.md']:shutil.copyfile(e/f,d/f)
for f in ['make.py','pace.py','guard.py']:call(e/f,*(['guard'] if f=='guard.py' else []))
check(d/'guard',e/'guard/strict.sha')
call(r/'detour.py','guard')
check(d/'detour',r/'detour/frozen.sha')
print('E76 both CPU tests ready')
call(r/'shape.py')
check(d/'shaped',r/'shaped/frozen.sha')
print('shaping test ready')
