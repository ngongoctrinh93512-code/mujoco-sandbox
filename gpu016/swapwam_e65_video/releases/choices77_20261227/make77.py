"""Rebuild E77 from the checked server release of E76."""
import sys,os,shutil,subprocess
from pathlib import Path
assert __debug__
r=Path(__file__).resolve().parent
b=Path('/data/swapwam_e65_video/releases/extent76_20261227')
d=Path(sys.argv[1]).resolve();d.mkdir(mode=0o700);os.chdir(d)
subprocess.run([sys.executable,'-Bu',str(b/'build76.py'),'runtime'],check=True)
for n in ('run77.py','shift77.py','protocol.md'):shutil.copyfile(r/n,d/n)
subprocess.run([sys.executable,'-Bu',str(r/'build77.py')],check=True)
assert (d/'pair/frozen.sha').read_bytes()==(r/'pair/frozen.sha').read_bytes()
for n in ('options77.py','try77.py','see77.py','cue77.py','test77.py','repeat/clock20.py'):
    shutil.copyfile(r/n,d/'pair'/Path(n).name)
(d/'pair/out').mkdir()
print('E77 ready at',d/'pair')
