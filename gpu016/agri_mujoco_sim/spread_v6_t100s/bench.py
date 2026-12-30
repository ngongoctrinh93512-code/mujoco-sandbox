from pathlib import Path
import numpy as np,base64,hashlib,json
p=Path('dem/response.npz')
with np.load(p) as z:
 assert not z['synthetic_interface']
 a=z['samples'].astype('<f4')
 assert a.shape==(2,5,4,1024,7)
Path('bench.html').write_text(Path('bench.tpl').read_text().replace('__SHA__',hashlib.sha256(p.read_bytes()).hexdigest()).replace('__CFG__',Path('physics.json').read_text()).replace('__BANK__',base64.b64encode(a.tobytes()).decode()))
