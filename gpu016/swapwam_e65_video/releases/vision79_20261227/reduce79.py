"""Trusted results only. Never import from control code."""
import numpy as np,json,sys,hashlib,csv
from pathlib import Path
folder,host,target=sys.argv[1:]
dest=Path(target);dest.mkdir(exist_ok=True)
def sha(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(p.read_text())
def one(stem,root):
    p=Path(root)/(stem+'.json');a=read(p);n=p.with_suffix('.npz')
    stable=read(Path('results')/(stem.split('_')[0]+'_prior.json'))
    hashes=a.pop('hashes');assert len(hashes)==a['steps']
    episode=a['records']
    state=np.load(n)['state']
    a['terminal_duplicate']=bool(state[-1,0]==state[-2,0])
    if a['terminal_duplicate']:
        assert a['metrics']['failure'] and np.array_equal(state[-2],state[-1])
        state=state[:-1]
    assert np.all(np.diff(state[:,0])>0)
    assert abs(state[-1,0]-a['metrics']['seconds'])<1.e-5
    mass=root.endswith('_mass')
    control=stable if not mass else read(Path(folder)/p.name)
    assert a['initial_hash']==control['initial_hash']
    assert (a['spec']==control['spec'])!=mass
    dif=next((k for k,(x,y) in enumerate(zip(hashes,control['hashes'])) if x!=y),None)
    if mass:gate=episode[1][0]
    else:gate=min([v['log'][-1][0] for v in a['sight'].values() if v['lock']]+[1e6])
    if gate==1e6:
        assert hashes==control['hashes'] and episode==control['records'] and a['metrics']==control['metrics'],stem
    else:assert dif is None or dif*.25>=gate-1.e-5,(stem,gate,dif)
    if a['arm']=='blank':
        assert all(not v['lock'] for v in a['sight'].values())
    a.update(hashes_digest=sha(''.join(hashes).encode()),experiment=root,first_diff=dif,before=gate,raw_sha=sha(p.read_bytes()),state_sha=sha(n.read_bytes()))
    for k,v in a['sight'].items():
        frames=np.load(n)[k]
        selected=[];valid=[];count=0
        for l in v['log']:
            if not selected or (l[4] is not None and count<3):selected.append(l[-1])
            if l[4] is not None:
                valid.append(l[0])
                count=sum(l[0]-t<=1.25 for t in valid)
        assert selected==[sha(f.tobytes()) for f in frames],(stem,k)
        v['image_hashes']=[sha(f.tobytes()) for f in frames]
    if a['metrics']['finished']:
        t=episode[1][0];stop=episode[2][0];s=np.arange(0,stop-t-1.e-6,.1)+t
        u=np.array(a['world']['B'])[:2]-np.array(a['world']['A'])[:2];u=u/np.linalg.norm(u)
        pos=np.array([np.interp(s,state[:,0],r) for r in state[:,1:4].T]).T-episode[1][5:8]
        pos[:,:2]=pos[:,:2]@np.array([[u[0],-u[1]],[u[1],u[0]]])
        speed=np.interp(s,state[:,0],np.linalg.norm(state[:,4:6],axis=1))
        gate=np.flatnonzero(np.linalg.norm(pos[:,:2],axis=1)>=20)[0]
        indices=gate+np.arange(10,201,10)
        a.update(gate_t=round(gate*.1,2),segment=np.c_[pos,speed][indices].round(7).tolist())
    with (dest/(p.stem+('_mass' if mass else '')+'.json')).open('x') as f:json.dump(a,f,separators=(',',':'),allow_nan=False)
ids=[r['case'] for r in csv.DictReader(open('jobs.csv')) if r['host']==host]
for i in ids:
    if folder=='results':one(i+'_prior',folder)
    one(i+'_tags',folder)
    if i[:4] in ('R338','R446','R092','R472'):one(i+'_blank',folder)
    if i[:4]=='R338' and folder=='clean_results':one(i+'_tags',folder+'_mass')
print('closed',folder,host,len(ids),flush=True)
