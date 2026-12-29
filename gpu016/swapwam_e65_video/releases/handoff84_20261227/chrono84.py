"""Time-forward refit. Keep all observed tasks of the later high-rise regime out of training."""
import sys,csv,json,os,hashlib,collections
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from fit83 import read,fit,check,save,exploration_pair
from pilot83 import predict
from batch83 import plan
out=Path('chrono');out.mkdir(exist_ok=True)
os.chdir(root)
ordered=[v['case'] for v in csv.DictReader(open('run/jobs.csv'))]
learning,held,rows=plan()
train=ordered[:30];test=ordered[30:]
assert set(train).isdisjoint(test) and len(test)==18
runs=[]
for i,arm,_ in rows:
    if i in train:
        r=read(Path('learn')/(i+'_'+arm+'.json'));check(r)
        runs.append(r)
assert len(runs)==100 and all(r['case'] not in test for r in runs)
models={k:fit(runs,k) for k in ('meter','still','video')}
values=[[np.mean([r['score']['undiscounted_return'] for r in runs if int(r['arm'][s+1])==i]) for i in range(5)] for s in [0,1]]
rule=''.join(str(np.argmax(x)) for x in values)
print('rule',rule,flush=True)
out=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else Path(__file__).resolve().parent/'chrono'
save(out/'weights.json',dict(models=models,values=values,rule=rule,learn=sorted(set(r['case'] for r in runs)),test=test))
labels=[]
for j,i in enumerate(test):
    if i in held:ref=[read(Path('test')/(i+'_fast.json'))]
    else:ref=[read(p) for p in sorted(Path('learn').glob(i+'_*.json'))]
    x=ref[0]['decisions'][0]['z']
    assert all(r['decisions'][0]['z']==x for r in ref)
    item=dict(case=i,rise=x[10],host=14 if (held.index(i)%2 if i in held else j%2) else 16,fast='11',bend='13',tuned=rule)
    for k,m in models.items():
        a=int(np.argmax(predict(m,0,x)))
        z=next((r['decisions'][1]['z'] for r in ref if r['decisions'][0]['a']==a),None)
        if z is None:print('requires first action',a,i,k);sys.exit(2)
        b=int(np.argmax(predict(m,1,z)))
        item[k]=str(a)+str(b)
    labels.append(item)
save(out/'choices.json',labels)
for k in ('meter','still','video'):print(k,collections.Counter(z[k] for z in labels))
print(collections.Counter((str(z['host']),a) for z in labels for a in set(z[k] for k in ('fast','bend','tuned','meter','still','video'))))
