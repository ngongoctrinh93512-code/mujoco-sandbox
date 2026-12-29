from pathlib import Path
import subprocess,sys,hashlib,shutil
base=Path('/data/swapwam_e65_video/releases/search75_20261227')
d=Path('wide')
subprocess.run([sys.executable,'-Bu',str(base/'build75.py'),'fair'],check=True)
subprocess.run([sys.executable,'-Bu',str(base/'strict75.py'),str(d)],check=True)
assert (d/'strict.sha').read_bytes()==(base/'strict/strict.sha').read_bytes()
for name in ('extent76.py','east32.npy'):shutil.copyfile(Path('extent')/name,d/name)
p=d/'plant.py';s=p.read_text()
assert s.count('        field.pads(out,meta)')==s.count('        half=(meta')==1
s='import extent76\n'+s.replace('        field.pads(out,meta)','        extent76.apply(out,meta)\n        field.pads(out,meta)').replace('        half=(meta','        extent76.validate(out,meta)\n        half=(meta')
p.write_text(s)
p=d/'shift75.py';p.write_text(p.read_text().replace('E75-strict','E76-extended'))
p=d/'trial75.py'
s=p.read_text().replace("    a['score75']=e.report75(a)", """    a['score75']=e.report75(a)
    import numpy as np
    m=e.e._model
    a['extent']=[int(m.hfield_ncol[0]),int(m.hfield_nrow[0]),*m.hfield_size[0].tolist(),e.e._ground_z(438.04,32.32)]
    assert a['extent'][:4]==[506,161,252.5,80.]
    assert a['extent'][4]==226.55206298828125
    """)
(d/'trial76.py').write_text(s)
(d/'wide.sha').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in sorted(d.iterdir()) if f.is_file()))
