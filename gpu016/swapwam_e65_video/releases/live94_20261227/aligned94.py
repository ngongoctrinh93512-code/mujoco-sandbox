from pathlib import Path
import json,hashlib,numpy as np,sys
from features94 import pix,run
hosts=sys.argv[1]
total=changed=0
for f in sorted(Path('clean94').glob('*.json')):
    a=json.loads(f.read_bytes());b=json.loads((Path('clips94')/f.name).read_bytes())
    assert not a.keys()^b.keys()
    assert all(a[k]==b[k] for k in a if k!='hashes')
    if not a['times']:continue
    n=f.with_suffix('.npz');x=np.load(n);y=np.load(Path('clips94')/n.name)
    for k in ('t','instruments'):assert np.array_equal(x[k],y[k])
    np.testing.assert_array_equal(np.load(str(f.with_suffix(''))+'_judge.npz')['swing'],np.load(Path('clips94')/(f.stem+'_judge.npz'))['swing'])
    m=x['rgb'];raw=y['rgb']
    def roughness(v):
        a=v.astype(np.int16).reshape(-1,128,2,128,3)
        return np.abs(np.diff(a,axis=3)).mean((1,3,4)).max(1)
    color=np.sum(raw[:,:,128:,0].astype(np.int16)-raw[:,:,128:,2]>18,axis=(1,2))>200
    error=roughness(raw)>15.
    assert np.array_equal(error,color),(f.stem,roughness(raw)[color].min(),roughness(raw)[~color].max())
    assert roughness(m).max()<15.
    assert all(12<pix(v)[5]<200 for v in m)
    assert error.any() and np.array_equal(m[~error],raw[~error])
    assert all(not error[j-8:j+1].any() for j,*_ in a['events'])
    assert all(a['hashes'][j]!=b['hashes'][j] for j in np.where(error)[0])
    total+=len(m);changed+=int(error.sum())
    if not Path('end94'+hosts+'.npy').exists():np.save('end94'+hosts+'.npy',np.stack([np.vstack([u[0],u[np.where(error)[0][0]],u[-1]]) for u in [raw,m]]))
print('corrected',changed,'of',total,flush=True)
if len(sys.argv)==2:
    src=Path('features94.py').read_text().replace('clips94','clean94')
    ns={'__name__':'emit'}
    exec(src,ns);ns['run'](hosts)
