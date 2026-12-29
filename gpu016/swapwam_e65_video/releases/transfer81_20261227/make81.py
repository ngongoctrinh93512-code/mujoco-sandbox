"""Private derived branch. Frozen E80 site, optics, assignment and receipt/landing checks."""
from pathlib import Path
import sys,shutil,subprocess
root=Path(__file__).resolve().parent
base=Path('/data/swapwam_e65_video/releases')
d=Path(sys.argv[1]).absolute()
assert not d.exists()
subprocess.run([sys.executable,'-Bu',str(base/'wide80_20261227/make80.py'),str(d),sys.argv[2]],check=True)
def patch(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
s=(d/'plant.py').read_text()
patch('import optics79','import optics79,observe81')
patch('    s=optics79.patch(s)','    s=observe81.patch(optics79.patch(s))')
patch('        self.optic=e.obs79=optics79.Optics(e,self.world79,self.arm79,engine)','''        self.optic=e.obs79=optics79.Optics(e,self.world79,self.arm79,engine)
        e.audit81=observe81.Meter(e,self.profile81)''')
(d/'plant.py').write_text(s)
for f in ['observe81.py','run81.py']:shutil.copy(root/f,d/f)
print('probe ready',d,flush=True)
