import sys,hashlib,json
from pathlib import Path
prior=Path(sys.argv[1]).resolve()
read=lambda p:json.loads(p.read_text())
out=[]
for z in read(Path('chrono/choices.json')):
    i=z['case'];arm={'11':'fast','13':'bend'}[z['video']]
    q=read(Path('clean/proof')/(i+'_video.json'))
    file=i+'_'+arm+'.json'
    p=next(s/file for s in (Path('base/repair84'),Path('base/guard84'),Path('base/forward'),prior/'extra',prior/'test') if (s/file).exists())
    x=read(p)
    keys=['spec','initial_hash','log','steps','metrics','records','landings','receipts','decisions','score','track']
    for k in keys:assert x[k]==q[k],(i,k)
    out.append([i,z['video'],arm,hashlib.sha256(json.dumps([q[k] for k in keys],sort_keys=True).encode()).hexdigest()])
print('identical closed loops',len(out))
assert len(out)==18
if len(sys.argv)>2:assert out==read(Path('proof.json'))
else:Path('proof.json').write_text(json.dumps(out,indent=1))
