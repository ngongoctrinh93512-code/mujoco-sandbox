from pathlib import Path
import shutil
b=Path('timed');d=Path('damped');d.mkdir()
for f in list(b.glob('*.py'))+[b/k for k in ['homes.json','inputs.sha','missing.py.txt','audit.csv','protocol.md']]:
    if not f.name.startswith('stress'):shutil.copyfile(f,d/f.name)
for k in ['static','scenario','cases']:(d/k).symlink_to((b/k).resolve())
p=d/'protocol.md';p.write_text(p.read_text()+Path('damped.md').read_text())
p=d/'rig.py';s=p.read_text()
needle='            tr=self.transfer'
assert s.count(needle)==1
src=(d/'missing.py.txt').read_text()
frag=src[src.index('            hook_sw = self._antiswing'):src.index('            self._hook_bias_xy = np.clip')]
frag='\n'.join('    '+v for v in frag.splitlines() if 'raw_hook_err_xy' not in v)
p.write_text(s.replace(needle,needle+'\n            if tr["first"] is None:\n'+frag+'\n                extra_acc_trim=hook_damp_xy'))

