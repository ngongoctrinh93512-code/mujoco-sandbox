import sys,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
P=Path(__file__).resolve().parent
R=P.parents[1]
sys.path.insert(0,str(R/'v9/whole'))
import energy
for f,h in json.loads((P/'fit.lock').read_text()).items():assert hashlib.sha256((P/f).read_bytes()).hexdigest()==h
cfg=json.loads((P/'policies.json').read_text())
grid=pd.read_csv(P/'grid.csv')
prior=pd.read_csv(R/'v8/adaptive/stability_grid.csv')
assert grid.shape[0]==len(prior)==1224
assert np.allclose(grid[prior.columns].select_dtypes('number'),prior.select_dtypes('number'))
scores=pd.read_csv(P/'scores.csv')
observed=np.load(P/'draws.npz')
assert len(scores)==40 and len(observed.files)==280
for l,j in energy.ev.read('jobs.json').items():
    for sc in ['iid','persistent']:
        k=l+'_'+sc
        for w,params in cfg[k].items():
            q=grid.query("line==@l and scene==@sc")
            obj=q.cost+int(w)*q.total
            assert np.isclose(obj[q.cut.eq(params['linear'][0])&q.beta.eq(params['linear'][1])].item(),obj.min())
            for tag,pol in params.items():
                x=energy.bench(l,sc,j,pol if tag=='Q' else tuple(pol))
                for field in ('total','seconds','low','negative','flights','kg','cost'):
                    assert np.allclose(x[field],observed[f'{k}_{w}_{tag}_{field}'],rtol=0,atol=1e-8)
                assert np.allclose(x['total'],x['first']+x['cycle']+x['closing']+x['empty'])
                r=scores[(scores.task==k)&(scores.w==int(w))&(scores.policy==tag)].iloc[0]
                assert np.isclose(r.objective,(x['seconds']+240*x['low']+int(w)*x['total']).mean())
        print('verified',k,flush=True)
print('PASS 1224 grids, 40,960 simulated shifts, 280 vectors, objective arithmetic, prior segment ledger and empty sorties.')
