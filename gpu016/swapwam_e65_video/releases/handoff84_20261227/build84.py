"""Install standalone E84, leaving all E83 defaults unchanged."""
from pathlib import Path
import sys,subprocess,shutil,hashlib
root=Path(__file__).resolve().parent
r=Path('/data/swapwam_e65_video/releases/policy83_20261227')
dest=Path(sys.argv[1]).resolve()
assert hashlib.sha256((r/'SHA256SUMS').read_bytes()).hexdigest()=='86f8e3042faa2ad53fc56bb64d485a57268b874e3712f31b65eae18c931a7b9d'
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=r,check=True)
subprocess.run([sys.executable,'-Bu',str(r/'build83.py'),str(dest)],check=True)
subprocess.run([sys.executable,'-Bu',str(root/'install84.py')],cwd=dest,check=True)
shutil.copyfile(root/'env84.py',dest/'run/env84.py')
print('E84 ready',dest,flush=True)
