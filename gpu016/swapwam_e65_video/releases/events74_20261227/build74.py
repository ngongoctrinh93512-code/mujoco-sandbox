"""Opt-in known-route disturbance. Only the judge chooses the plan, once per fixed job ordinal."""
from pathlib import Path
import os,sys,hashlib,subprocess,shutil
root=Path(__file__).resolve().parent
base=Path('/data/swapwam_e65_video/releases/rate_20261227')
d=Path(sys.argv[1])
subprocess.run([sys.executable,'-Bu',str(base/'build73.py'),str(d)],check=True)
assert (d/'frozen.sha').read_bytes()==(base/'fair/frozen.sha').read_bytes()
for name in ['shift74.py','trial74.py']:shutil.copyfile(root/name,d/name)
shutil.copyfile(root/'center/repeat.py',d/'repeat.py')
p=d/'plant.py';s=p.read_text()
assert s.count('    scope={}')==s.count('e.heading73=[];')==1
s='import repeat\n'+s.replace('    scope={}', '    s=repeat.patch(s)\n    scope={}').replace('e.heading73=[];', 'e.reseat=self.inject74();e.heading73=[];')
p.write_text(s)
(d/'verified.sha').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in sorted(d.iterdir()) if f.is_file()))

