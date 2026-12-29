"""Camera lookup for an observed 1 Hz history only. No response labels."""
import numpy as np
from pathlib import Path
import json,hashlib
D=Path('cmdp_pose6')
def lookup(history):
    # Interpolate completed half-seconds only. Pad at leg entry.
    a=np.asarray(history[-9:],float)
    assert a.ndim==2 and a.shape[1]==2
    arr=np.empty((17,2),float)
    arr[::2]=np.pad(a,((9-len(a),0),(0,0)),mode='edge')
    arr[1::2]=(arr[::2][1:]+arr[::2][:-1])*.5
    return np.stack([np.floor(np.maximum(0.,arr[:,0])/5.),np.rint(arr[:,1]/5.)],1).astype(int)
def prepare():
    z=np.load('cmdp_dynamic5/data.npz')
    pairs={};paths={};inputs=[]
    for f in sorted(Path('cmdp_dynamic5').glob('A*_?.json')):
        r=json.loads(f.read_text())
        assert r['site'] in ('A0009_S0026','A0034_S0081','A0058_S0132') and r['k'] in range(6)
        for leg in r['legs']:
            history=[]
            for c in leg['commands']:
                history.append([r['d']-c['remaining'],c['dem_relative']])
                key=(r['seed'],c['t'])
                assert key not in paths
                paths[key]=(lookup(history),*history[-1])
    for site,leg,group,t in zip(z['site'],z['leg'],z['group'],z['t']):
        q,s,h=paths[group,t]
        ids=[(str(site),str(leg),int(x),int(a)) for x,a in q]
        assert -1.e-6<=s-5*q[-1,0]<5. and abs(h-5*q[-1,1])<=2.5
        inputs.append((ids,s,h))
        pairs.update(dict.fromkeys(ids))
    keys=sorted(pairs)
    index={k:j for j,k in enumerate(keys)}
    clips=np.array([[index[k] for k in row[0]] for row in inputs],dtype=np.int32)
    (D/'keys.json').write_text(json.dumps(keys))
    np.savez_compressed(D/'input.npz',clip=clips,t=z['t'],group=z['group'],travelled=[r[1] for r in inputs],
        height=[r[2] for r in inputs],sha=hashlib.sha256(Path('cmdp_dynamic5/data.npz').read_bytes()).hexdigest())
    print('poses',len(keys),'segments',len(clips),'clips',len(set(map(tuple,clips))),flush=True)
if __name__=='__main__':
    D.mkdir(exist_ok=True)
    prepare()
