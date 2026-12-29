from pathlib import Path
import shutil,json,hashlib
B=Path('/data/swapwam_e65_video/releases')
d=Path('drop');d.mkdir()
for k in (B/'rate_20261227/runtime/rate').iterdir():shutil.copyfile(k,d/k.name)
for k in ['static','cases']:(d/k).symlink_to(B/'mission_20261227/policy'/k)
(d/'scenario').symlink_to(B/'clearance_20261227/runtime/scenario')
for k in ['repeat.py','plan.md','jobs.json','launch74.py']:shutil.copyfile(k,d/k)
p=d/'fix_env.py';s='import repeat\n'+p.read_text()
assert s.count('    scope={}')==s.count('e.heading73=[];')==1
p.write_text(s.replace('    scope={}', '    s=repeat.patch(s)\n    scope={}').replace('e.heading73=[];', 'e.reseat=repeat.ReSeat(*json.loads(os.environ["TEST74"]));e.heading73=[];'))
p=d/'test_fix.py';s=p.read_text()
s=s.replace('result=dict(shifts=',"result=dict(reseat={k:v for k,v in vars(e.e.reseat).items() if k not in ('pad','anchor','samples')},shifts=").replace('obs=vals,mask=',"reseat=e.e.reseat.samples,obs=vals,mask=")
assert 'result=dict(reseat' in s
p.write_text(s)
files=sorted(f for f in d.iterdir() if f.is_file())
(d/'frozen.sha').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in files))

