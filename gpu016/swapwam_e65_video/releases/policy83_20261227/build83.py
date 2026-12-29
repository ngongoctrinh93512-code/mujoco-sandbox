"""Prepare a fresh, isolated E83 simulator alongside the E81 release."""
from pathlib import Path
import shutil,sys,subprocess
root=Path(__file__).resolve().parent
base=Path('/data/swapwam_e65_video/releases')
ref=base/'transfer81_20261227'
work=Path(sys.argv[1]).absolute()
work.mkdir(exist_ok=True,parents=True)
if any(work.iterdir()):raise ValueError('need fresh work directory')
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=ref,check=True)
for cmd in ([ref/'pin81.py',work/'engine'],[base/'vision79_20261227/scene/restore79.py',work/'world'],[ref/'build81.py',work/'run',work/'world']):
    subprocess.run([sys.executable,'-Bu',*map(str,cmd)],check=True)
for n in ['env83.py','pilot83.py','drive83.py','captest83.py','example83.py']:shutil.copyfile(root/n,work/'run'/n)
for n in ['batch83.py','fit83.py','pilot83.py','score83.py']:shutil.copyfile(root/n,work/n)
for n in ['video','meter','still','rules83']:shutil.copyfile(root/'weights'/(n+'.json'),work/(n+'.json'))
assert (work/'run/jobs.csv').read_bytes()==(root/'run/jobs.csv').read_bytes()
print('E83 ready at',work,flush=True)
