"""CPU on 14. Keep features and labels separate, no deserialization of model weights."""
from pathlib import Path
import csv,json,numpy as np
root=Path('/data/swapwam_e54_oracle')
def features(x):
    x=x.astype(np.float32)/255.
    pool=lambda v:v.reshape(4,32,8,32,3).mean((1,3)).ravel()
    return np.r_[pool(x[-1]),pool(x[-1]-x[0]),pool(abs(np.diff(x,axis=0)).mean(0))]
obs=[];movie=[];back=[];repeat=[];sites=[];ids=[]
for i in range(36):
    k=f'w{i:02}x'
    c=json.loads((root/'bench/nodes'/f'{k}.json').read_text())
    a,b=c['candidates'][:2]
    assert a['kg']==b['kg'] and a['ys']==b['ys'] and a['hs']==b['hs']
    assert (a['speed'],b['speed'])==(13.7,11.5)
    with np.load(root/'bench/nodes'/f'{k}.npz',allow_pickle=False) as n:
        assert np.allclose(n['t'],c['t']+np.arange(-16,1)*.25) and not n['is_loaded'][-1]
    with np.load(root/'bench/prefix'/f'{k}_h.npz',allow_pickle=False) as z:
        assert str(z['sha'])==c['sha']
        x=z['history']
        assert x.shape==(17,128,256,3) and x.dtype==np.uint8
        movie.append(features(x));back.append(features(np.concatenate([x[:-1][::-1],x[-1:]])))
        repeat.append(features(np.repeat(x[-1:],17,axis=0)))
    obs.append([c['soc'],*c['vel'],a['kg']]);sites.append(c['site']);ids.append(k)
np.savez('obs.npz',ids=ids,obs=obs,movie=movie,back=back,repeat=repeat)
labels=list(csv.DictReader((root/'out/report/branches.csv').open(encoding='utf-8-sig')))
assert len(labels)==216
v=[]
for i,k in enumerate(ids):
    pair=labels[i*6:i*6+2]
    for j,d in enumerate(pair):
        assert d['k']==k and int(d['a'])==j and d['site']==sites[i] and float(d['initial_kg'])==obs[i][-1]
    v.append([[float(d[t]) for t in ['ok60','net','sec','kg','wh']] for d in pair])
np.savez('judge.npz',ids=ids,sites=sites,v=v)
print('paired video inputs',len(ids),flush=True)
